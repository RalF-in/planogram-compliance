"""F3 open-set rules (E2). A crop keeps its top-1 label only if it passes the rule, else 'unknown'.

Unknown-scores per crop:
  cos     top-1 cosine similarity (v1 rule)
  margin  top-1 cosine minus the best cosine of any OTHER product in the top-k (search returns distinct
          products, so the runner-up is always a different product)
  inliers SIFT RANSAC inliers between the crop and the top-1 product's gallery image (geometric check)
Rules (thresholds chosen on gp180_val with the A4 objective: max unknown rejection, known top-1 drop <= 5 pp):
  cosine            accept iff cos >= t_cos
  margin            accept iff margin >= t_margin
  inliers           accept iff inliers >= t_inl
  cosine_or_inliers reject iff cos < t_cos OR inliers < t_inl   (= accept iff both pass)
"""
from __future__ import annotations

import numpy as np

RULES = {"cosine": ("cos",), "margin": ("margin",), "inliers": ("inliers",), "cosine_or_inliers": ("cos", "inliers")}
_KEY = {"cos": "t_cos", "margin": "t_margin", "inliers": "t_inl"}


def margins(res) -> np.ndarray:
    return np.array([(r[0][1] - max(s for _, s in r[1:])) if len(r) > 1 else (r[0][1] + 1 if r else -np.inf)
                     for r in res], np.float64)


def openset_features(rec, crops, res, local=None) -> dict[str, np.ndarray]:
    """cos / margin / inliers for each crop given its top-k result list `res` from rec.topk(crops)."""
    local = local or rec.local
    cos = np.array([r[0][1] if r else -np.inf for r in res], np.float64)
    F = {"cos": cos, "margin": margins(res)}
    if local is not None:
        pos = {l: i for i, l in enumerate(local.labels)}
        F["inliers"] = np.array([local.query(c, topk=1, candidates=[pos[r[0][0]]])[0][1]
                                 if r and r[0][0] in pos else 0 for c, r in zip(crops, res)], np.float64)
    return F


def accept(rule: str, thresholds: dict, feats: dict) -> np.ndarray:
    ok = None
    for f in RULES[rule]:
        t = thresholds.get(_KEY[f])
        a = np.ones(len(feats[f]), bool) if t is None else feats[f] >= t
        ok = a if ok is None else ok & a
    return ok


def _cands(v: np.ndarray, integer: bool) -> np.ndarray:
    v = v[np.isfinite(v)]
    return np.unique(np.round(v)) if integer else np.unique(v)


def tune_rule(rule: str, known: dict, known_correct: np.ndarray, unknown: dict, max_drop_pp: float = 5.0) -> dict:
    """Grid over the rule's thresholds (every observed value; None = no threshold). Same objective as
    retrieval.index.tune_threshold: maximise unknown rejection s.t. known top-1 drops <= max_drop_pp."""
    feats = RULES[rule]
    base = 100.0 * known_correct.mean()
    grids = [[None] + list(_cands(np.r_[known[f], unknown[f]], f == "inliers")) for f in feats]
    best = {"thresholds": {_KEY[f]: None for f in feats}, "unknown_rejected": 0.0, "known_top1": base, "drop_pp": 0.0}
    # vectorise the last feature, loop over the others (at most 2 features)
    last = feats[-1]
    lv = np.array([-np.inf if t is None else t for t in grids[-1]])
    for head in (np.array(np.meshgrid(*grids[:-1], indexing="ij")).reshape(len(feats) - 1, -1).T
                 if len(feats) > 1 else [()]):
        th = {_KEY[f]: (None if t is None else float(t)) for f, t in zip(feats[:-1], head)}
        ka = accept(rule, {**th, _KEY[last]: None}, known) if len(feats) > 1 else np.ones(len(known_correct), bool)
        ua = accept(rule, {**th, _KEY[last]: None}, unknown) if len(feats) > 1 else np.ones(len(unknown[last]), bool)
        kp = (ka & known_correct)[:, None] & (known[last][:, None] >= lv[None, :])      # (n_known, T)
        up = ua[:, None] & (unknown[last][:, None] >= lv[None, :])
        top1 = 100.0 * kp.mean(0); rej = 100.0 * (1 - up.mean(0))
        ok = base - top1 <= max_drop_pp + 1e-9
        if not ok.any():
            continue
        j = int(np.argmax(np.where(ok, rej, -1)))
        if rej[j] > best["unknown_rejected"] + 1e-12:
            best = {"thresholds": {**th, _KEY[last]: None if grids[-1][j] is None else float(grids[-1][j])},
                    "unknown_rejected": float(rej[j]), "known_top1": float(top1[j]), "drop_pp": float(base - top1[j])}
    return best
