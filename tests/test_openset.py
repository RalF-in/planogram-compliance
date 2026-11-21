"""E2: open-set unknown-scores and the validation tuner."""
import numpy as np

from plano.openset import accept, margins, tune_rule
from plano.retrieval.index import tune_threshold


def test_margin_is_top1_minus_best_other():
    res = [[("a", 0.9), ("b", 0.7), ("c", 0.8)], [("a", 0.5)], []]
    m = margins(res)
    assert np.isclose(m[0], 0.1) and np.isclose(m[1], 1.5) and m[2] == -np.inf


def test_cosine_rule_matches_v1_tuner():
    rng = np.random.default_rng(0)
    ks, us = rng.uniform(0.5, 1, 200), rng.uniform(0.3, 0.8, 80)
    kc = rng.random(200) < 0.7
    v1 = tune_threshold(ks, kc, us, 5.0)
    v2 = tune_rule("cosine", {"cos": ks}, kc, {"cos": us}, 5.0)
    assert np.isclose(v1["unknown_rejected"], v2["unknown_rejected"])
    assert np.isclose(v1["threshold"], v2["thresholds"]["t_cos"])


def test_combination_uses_second_score_when_cosine_cannot_separate():
    # cosine is uninformative (same distribution); inliers separate knowns (many) from unknowns (few)
    rng = np.random.default_rng(1)
    n_k, n_u = 100, 50
    known = {"cos": rng.uniform(0.6, 0.9, n_k), "inliers": rng.integers(15, 40, n_k).astype(float)}
    unknown = {"cos": rng.uniform(0.6, 0.9, n_u), "inliers": rng.integers(0, 10, n_u).astype(float)}
    kc = np.ones(n_k, bool)
    c = tune_rule("cosine", {"cos": known["cos"]}, kc, {"cos": unknown["cos"]}, 5.0)
    b = tune_rule("cosine_or_inliers", known, kc, unknown, 5.0)
    assert c["unknown_rejected"] < 20
    assert b["unknown_rejected"] == 100.0 and b["drop_pp"] <= 5.0
    acc_k = accept("cosine_or_inliers", b["thresholds"], known)
    acc_u = accept("cosine_or_inliers", b["thresholds"], unknown)
    assert acc_k.mean() >= 0.95 and not acc_u.any()


def test_drop_constraint_respected_and_none_means_no_threshold():
    known = {"inliers": np.array([0., 0, 0, 30, 30])}
    unknown = {"inliers": np.array([0., 0])}
    kc = np.ones(5, bool)
    r = tune_rule("inliers", known, kc, unknown, 5.0)   # any threshold > 0 drops 60 pp -> keep all
    assert r["thresholds"]["t_inl"] in (None, 0.0) and r["unknown_rejected"] == 0.0
    assert accept("inliers", {"t_inl": None}, known).all()
