"""CPU-only unit tests on synthetic data (no datasets needed): python -m pytest -q"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano.augment import augment  # noqa: E402
from plano.data import Planogram, read_tonioni_planogram  # noqa: E402
from plano.inject import inject, score_injection  # noqa: E402
from plano.metrics import average_precision, recall_at_iou  # noqa: E402
from plano.retrieval.index import GalleryIndex, apply_threshold, tune_threshold  # noqa: E402
from plano.retrieval.local import LocalMatcher  # noqa: E402
from plano.shelf import check_compliance, group_rows, needleman_wunsch  # noqa: E402
from plano.splits import openset_holdout, read_split, write_split  # noqa: E402


def shelf(rows, w=50, h=80, tilt=0.0):
    """Synthetic detections for a planogram-like list of rows."""
    boxes, labels = [], []
    for r, row in enumerate(rows):
        for c, lab in enumerate(row):
            x = 10 + c * (w + 5); y = 10 + r * (h + 30) + tilt * x
            boxes.append([x, y, x + w, y + h]); labels.append(lab)
    return np.array(boxes, np.float32), labels


ROWS = [list("ABCDEFGH"), list("IJKLMNOP"), list("QRSTUVWX")]


def test_group_rows_with_tilt():
    b, l = shelf(ROWS, tilt=0.15)
    rows = group_rows(b, 0.5)
    assert [[l[i] for i in r] for r in rows] == ROWS


def test_nw_alignment():
    s, pairs = needleman_wunsch(list("ABCD"), list("ABD"))
    assert (2, None) in pairs and s == 2 * 3 - 1


def test_full_compliance_and_statuses():
    b, l = shelf(ROWS)
    assert check_compliance(Planogram("p", ROWS), b, l).compliance == 100.0
    l2 = l.copy(); l2[1] = "Z"; l2[2] = "unknown"
    keep = [i for i in range(len(l2)) if i != 5]                 # 'F' missing from shelf
    rep = check_compliance(Planogram("p", ROWS), b[keep], [l2[i] for i in keep])
    st = {(s.row, s.slot): s.status for s in rep.slots}
    assert st[(0, 1)] == "misplaced" and st[(0, 2)] == "unknown" and st[(0, 5)] == "missing"
    assert rep.counts()["correct"] == len(l) - 3


def test_injection_detected():
    b, l = shelf(ROWS)
    plano = Planogram("p", ROWS)
    cat = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    tot = {"violations": 0, "detected": 0, "unchanged": 0, "false_alarms": 0}
    for seed in range(30):
        inj = inject(plano, 0.15, seed, cat)
        sc = score_injection(inj, check_compliance(inj.planogram, b, l))
        for k in tot: tot[k] += sc[k]
    assert tot["detected"] / tot["violations"] >= 0.8, tot
    assert tot["false_alarms"] / tot["unchanged"] <= 0.10, tot


def test_injection_seeded():
    p = Planogram("p", ROWS)
    a, b = inject(p, 0.2, 7, list("xyz")), inject(p, 0.2, 7, list("xyz"))
    assert a.planogram.rows == b.planogram.rows


def test_tonioni_reader(tmp_path):
    # 2 rows x 2: 0 1 / 2 3 ; n links point up
    objs = [{"img_path": f"Food/X/{i}.jpg", "width": 1, "height": 1} for i in range(4)]
    g = [{"ogg": 0, "n": -1, "s": 2, "e": 1, "w": -1}, {"ogg": 1, "n": -1, "s": 3, "e": -1, "w": 0},
         {"ogg": 2, "n": 0, "s": -1, "e": 3, "w": -1}, {"ogg": 3, "n": 1, "s": -1, "e": -1, "w": 2}]
    f = tmp_path / "s1_1.json"; f.write_text(json.dumps({"objects": objs, "graph": g}))
    assert read_tonioni_planogram(f).rows == [["Food/X/0", "Food/X/1"], ["Food/X/2", "Food/X/3"]]


def test_index_add_remove_threshold():
    rng = np.random.default_rng(0)
    v = rng.normal(size=(10, 16)).astype(np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
    g = GalleryIndex("x")
    for i in range(10): g.add(f"p{i}", v[i:i + 1])
    res = g.search(v[3:4], 5)
    assert res[0][0][0] == "p3"
    g.remove("p3")
    assert apply_threshold(g.search(v[3:4], 5), 0.99) == ["unknown"]
    g.add("p3", v[3:4])                                           # F6 add-a-SKU
    assert g.search(v[3:4], 1)[0][0][0] == "p3"


def test_tune_threshold():
    ks = np.array([0.9, 0.8, 0.85, 0.7]); kc = np.array([1, 1, 1, 0], bool); us = np.array([0.5, 0.6, 0.75])
    t = tune_threshold(ks, kc, us, 5.0)
    assert t["drop_pp"] <= 5 and t["unknown_rejected"] == 100.0


def test_local_matcher_and_augment():
    rng = np.random.default_rng(1)
    imgs = {}
    for k in range(3):
        im = np.zeros((200, 140, 3), np.uint8)
        for _ in range(40):
            c = tuple(int(x) for x in rng.integers(0, 255, 3))
            p = rng.integers(0, 140, 2); q = p + rng.integers(5, 40, 2)
            cv2.rectangle(im, tuple(int(x) for x in p), tuple(int(x) for x in q), c, -1)
        imgs[f"s{k}"] = im
    m = LocalMatcher("sift")
    for k, im in imgs.items(): m.add(k, im)
    q = augment(imgs["s1"], 1, seed=3)[0]
    assert m.query(q, 3)[0][0] == "s1"


def test_metrics():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], np.float32)
    assert recall_at_iou(gt, gt[:1]) == (1, 2)
    assert abs(average_precision([(gt, gt, np.array([0.9, 0.8]))]) - 1.0) < 1e-6


def test_split_hash(tmp_path):
    f = tmp_path / "x.txt"; write_split(f, ["a", "b"])
    assert read_split(f) == ["a", "b"]
    f.write_text("a\nc\n")
    try:
        read_split(f); assert False
    except RuntimeError:
        pass
    k, u = openset_holdout([f"p{i}" for i in range(100)], 0.2, 437)
    assert len(u) == 20 and not set(k) & set(u)


# ----------------------------------------------------------------- C7 error analysis
def test_error_causes():
    from plano.errors import analyse_shelf, pick_examples, recognition_cause, summarise
    known = {"Food/Cereals/1", "Food/Cereals/2", "Food/Coffee/1"}
    assert recognition_cause("Food/Cereals/1", "Food/Cereals/1", known) is None
    assert recognition_cause("Food/Cereals/1", "Food/Cereals/2", known) == "confused_same_category"
    assert recognition_cause("Food/Cereals/1", "Food/Coffee/1", known) == "confused_other_category"
    assert recognition_cause("Food/Cereals/1", "unknown", known) == "known_rejected"
    assert recognition_cause("Food/Tea/9", "Food/Coffee/1", known) == "unknown_accepted"
    assert recognition_cause("Food/Tea/9", "unknown", known) is None

    rows = [["Food/Cereals/1", "Food/Cereals/2", "Food/Coffee/1"]]
    b, gt = shelf(rows)
    pred = ["Food/Cereals/1", "Food/Coffee/1", "Food/Coffee/1"]
    res = [[(p, 0.9)] for p in pred]
    det = np.vstack([b[[0, 2]], [[500, 500, 540, 580]]])        # middle facing missed + one false box
    fs = analyse_shelf("s", b, gt, pred, res, known, check_compliance(Planogram("s", rows), b, pred), det)
    c = summarise(fs)["counts"]
    assert c["confused_other_category"] == 1 and c["missed_detection"] == 1 and c["false_detection"] == 1
    assert c["alignment_error"] == 0
    assert len(pick_examples(fs, 1)) == 3


def _textured(rng, h=200, w=140, n=40):
    im = np.zeros((h, w, 3), np.uint8)
    for _ in range(n):
        c = tuple(int(x) for x in rng.integers(0, 255, 3))
        p = rng.integers(0, w, 2); q = p + rng.integers(5, 40, 2)
        cv2.rectangle(im, tuple(int(x) for x in p), tuple(int(x) for x in q), c, -1)
        cv2.circle(im, tuple(int(x) for x in rng.integers(0, w, 2)), int(rng.integers(3, 15)), c, 2)
    return im


def test_voting_matcher_ranks_right_product_first():
    """Global FLANN index + ratio-test voting + RANSAC on a 30-product synthetic gallery (SIFT and ORB),
    sequential and multiprocess queries agree."""
    rng = np.random.default_rng(7)
    gal = {f"p{k}": _textured(rng) for k in range(30)}
    for kind in ("sift", "orb"):
        m = LocalMatcher(kind)
        for k, im in gal.items():
            m.add(k, im)
        targets = ["p3", "p17", "p29"]
        qs = [augment(gal[t], 1, seed=11)[0] for t in targets]
        seq = [m.query(q, 3) for q in qs]
        assert [r[0][0] for r in seq] == targets, (kind, seq)
        assert all(r[0][1] >= m.min_inliers for r in seq)
        assert m.query_many(qs, 3, workers=2) == seq
