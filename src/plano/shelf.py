"""F4 shelf structure: rows, left-to-right order, sequence alignment with the planogram,
per-slot status {correct, misplaced, missing, unknown} (+ 'extra' detections) and compliance %."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

UNKNOWN = "unknown"


# ----------------------------------------------------------------- rows
def estimate_tilt(boxes: np.ndarray) -> float:
    """Median slope between each box and its nearest right-hand neighbour on the same shelf."""
    if len(boxes) < 3:
        return 0.0
    c = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2]
    h = boxes[:, 3] - boxes[:, 1]
    slopes = []
    for i in range(len(c)):
        dx = c[:, 0] - c[i, 0]
        dy = c[:, 1] - c[i, 1]
        ok = (dx > 0) & (np.abs(dy) < 0.5 * h[i])
        if ok.any():
            j = np.where(ok)[0][np.argmin(dx[ok])]
            slopes.append(dy[j] / max(dx[j], 1e-6))
    return float(np.median(slopes)) if slopes else 0.0


def group_rows(boxes: np.ndarray, eps_frac: float = 0.5, deskew: bool = True) -> list[list[int]]:
    """Group box indices into shelf rows (top->bottom), each ordered left->right."""
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(boxes) == 0:
        return []
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    if deskew:
        cy = cy - estimate_tilt(boxes) * cx          # remove linear slant
    eps = eps_frac * float(np.median(boxes[:, 3] - boxes[:, 1]))
    order = np.argsort(cy)
    rows, cur, last = [], [int(order[0])], cy[order[0]]
    for i in order[1:]:
        if cy[i] - last > eps:
            rows.append(cur)
            cur = []
        cur.append(int(i))
        last = cy[i]
    rows.append(cur)
    return [sorted(r, key=lambda i: cx[i]) for r in rows]


# ----------------------------------------------------------------- alignment
def needleman_wunsch(expected: list[str], observed: list[str], match=2.0, mismatch=-1.0, gap=-1.0):
    """Global alignment. Returns (score, pairs) with pairs = [(i|None, j|None), ...] in order."""
    n, m = len(expected), len(observed)
    S = np.zeros((n + 1, m + 1))
    S[:, 0] = gap * np.arange(n + 1)
    S[0, :] = gap * np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = match if expected[i - 1] == observed[j - 1] else mismatch
            S[i, j] = max(S[i - 1, j - 1] + s, S[i - 1, j] + gap, S[i, j - 1] + gap)
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            s = match if expected[i - 1] == observed[j - 1] else mismatch
            if np.isclose(S[i, j], S[i - 1, j - 1] + s):
                pairs.append((i - 1, j - 1)); i -= 1; j -= 1; continue
        if i > 0 and np.isclose(S[i, j], S[i - 1, j] + gap):
            pairs.append((i - 1, None)); i -= 1; continue
        pairs.append((None, j - 1)); j -= 1
    return float(S[n, m]), pairs[::-1]


@dataclass
class SlotResult:
    row: int
    slot: int
    expected: str
    observed: str | None
    status: str                      # correct | misplaced | missing | unknown
    det_index: int | None = None


@dataclass
class ComplianceReport:
    planogram: str
    slots: list[SlotResult] = field(default_factory=list)
    extras: list[dict] = field(default_factory=list)   # detections not in the planogram

    @property
    def compliance(self) -> float:
        n = len(self.slots)
        return 100.0 * sum(s.status == "correct" for s in self.slots) / n if n else 0.0

    def counts(self) -> dict:
        out = {k: 0 for k in ("correct", "misplaced", "missing", "unknown")}
        for s in self.slots:
            out[s.status] += 1
        out["extra"] = len(self.extras)
        return out

    def to_dict(self) -> dict:
        return {
            "planogram": self.planogram,
            "compliance_pct": round(self.compliance, 2),
            "counts": self.counts(),
            "slots": [s.__dict__ for s in self.slots],
            "extras": self.extras,
        }


def check_compliance(planogram, det_boxes: np.ndarray, det_labels: list[str], cfg: dict | None = None
                     ) -> ComplianceReport:
    """Compare detections (boxes + recognised labels, 'unknown' allowed) with a planogram."""
    cfg = cfg or {}
    ms, mm, gp = cfg.get("match_score", 2.0), cfg.get("mismatch_score", -0.5), cfg.get("gap_penalty", -1.5)
    det_rows = group_rows(det_boxes, cfg.get("row_eps_frac", 0.5))
    obs_rows = [[det_labels[i] for i in r] for r in det_rows]
    P, D = len(planogram.rows), len(obs_rows)

    # Row matching: maximise total alignment score (robust to missing rows / vertical flips).
    align_cache = {}
    M = np.full((P, max(D, 1)), -1e9)
    for p in range(P):
        for d in range(D):
            align_cache[p, d] = needleman_wunsch(planogram.rows[p], obs_rows[d], ms, mm, gp)
            M[p, d] = align_cache[p, d][0]
    rep = ComplianceReport(planogram.name)
    matched = {}
    if D:
        r, c = linear_sum_assignment(-M)
        matched = {int(p): int(d) for p, d in zip(r, c) if M[p, d] > -1e9}

    for p, row in enumerate(planogram.rows):
        if p not in matched:
            for s, e in enumerate(row):
                rep.slots.append(SlotResult(p, s, e, None, "missing"))
            continue
        d = matched[p]
        for i, j in align_cache[p, d][1]:
            det_idx = det_rows[d][j] if j is not None else None
            if i is None:
                rep.extras.append({"row": p, "det_index": det_idx, "observed": obs_rows[d][j],
                                   "box": [float(v) for v in det_boxes[det_idx]]})
                continue
            exp = row[i]
            if j is None:
                status, obs = "missing", None
            else:
                obs = obs_rows[d][j]
                status = "correct" if obs == exp else (UNKNOWN if obs == UNKNOWN else "misplaced")
            rep.slots.append(SlotResult(p, i, exp, obs, status, det_idx))
    for d in set(range(D)) - set(matched.values()):
        for j, det_idx in enumerate(det_rows[d]):
            rep.extras.append({"row": None, "det_index": det_idx, "observed": obs_rows[d][j],
                               "box": [float(v) for v in det_boxes[det_idx]]})
    return rep
