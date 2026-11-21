"""C7: failure analysis on the GP-180 TEST shelves -> outputs/failures/

python scripts/error_analysis.py                    # GT boxes + detector (if weights exist)
python scripts/error_analysis.py --per-cause 4      # more examples per cause

Writes
  outputs/failures/failures.json        every failure with its cause, scores and top-5
  outputs/failures/summary.json         counts per cause + most frequent confusions
  outputs/failures/<cause>/NN_*.jpg     panels: shelf context | crop | predicted gallery image
  outputs/failures/montage.jpg          all picked examples, grouped by cause (report figure)
Results are also merged into outputs/results.json under "C7".
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import Ctx, recogniser  # noqa: E402
from plano.config import load_config, seed_everything  # noqa: E402
from plano.errors import CAUSES, analyse_shelf, pick_examples, summarise  # noqa: E402
from plano.pipeline import crop, read_bgr  # noqa: E402
from plano.shelf import UNKNOWN, check_compliance  # noqa: E402

H = 220  # panel height


def fit(img, h=H):
    if img is None or img.size == 0:
        return np.full((h, h // 2, 3), 40, np.uint8)
    s = h / img.shape[0]
    return cv2.resize(img, (max(1, int(img.shape[1] * s)), h))


def label_bar(w, text, colour=(255, 255, 255)):
    bar = np.zeros((34, w, 3), np.uint8)
    for k, line in enumerate(text.split("\n")[:2]):
        cv2.putText(bar, line[:110], (6, 14 + 15 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1, cv2.LINE_AA)
    return bar


def panel(shelf_img, f, gallery):
    x1, y1, x2, y2 = map(int, f.box)
    ctx_img = shelf_img.copy()
    cv2.rectangle(ctx_img, (x1, y1), (x2, y2), (0, 0, 255), max(3, shelf_img.shape[1] // 300))
    w, h = x2 - x1, y2 - y1
    ctx_img = crop(ctx_img, [x1 - 2 * w, y1 - h, x2 + 2 * w, y2 + h])
    parts = [fit(ctx_img), fit(crop(shelf_img, f.box))]
    if f.pred and f.pred != UNKNOWN and f.pred in gallery:
        parts.append(fit(read_bgr(gallery[f.pred])))
    if f.gt and f.gt in gallery and f.cause.startswith(("confused", "known_rejected")):
        parts.append(fit(read_bgr(gallery[f.gt])))
    body = np.hstack([np.pad(p, ((0, 0), (0, 6), (0, 0))) for p in parts])
    sc = "" if f.score is None else f" s={f.score:.3f}"
    txt = f"{f.cause} | {f.shelf}{sc} {f.note}\nGT={f.gt}  PRED={f.pred}   [context | crop | pred | GT]"
    return np.vstack([label_bar(body.shape[1], txt), body])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", default=None)
    ap.add_argument("--per-cause", type=int, default=3)
    ap.add_argument("--no-detector", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config); seed_everything(cfg["seed"])
    ctx = Ctx(cfg)
    method = a.method or cfg["retrieval"]["method"]

    # open-set setting, as in A4: index of KNOWN products + threshold tuned on validation
    rec = recogniser(ctx, method, "known")
    rec.load_openset()                      # v1 cosine threshold or the E2 rule (configs: openset.rule)
    if rec.threshold is None and rec.rule_thr is None:
        print("WARNING: no tuned threshold found - run `evaluate.py --task tune` first; known_rejected will be 0")
    use_det = not a.no_detector and Path(cfg["paths"]["detector_weights"]).exists()

    out = Path(cfg["paths"]["outputs"]) / "failures"; out.mkdir(parents=True, exist_ok=True)
    fails, images = [], {}
    for n in ctx.test:
        ann, plano = ctx.ann(n), ctx.plano(n)
        img = read_bgr(ann.image_path)
        labels, res = rec.recognise([crop(img, b) for b in ann.boxes])
        rep = check_compliance(plano, ann.boxes, labels, cfg["shelf"])
        det = ctx.detector(img)[0] if use_det else None
        fs = analyse_shelf(n, ann.boxes, ann.labels, labels, res, ctx.known, rep, det)
        fails += fs
        if fs: images[n] = ann.image_path
        print(f"{n}: {len(fs)} failures")

    summ = summarise(fails)
    summ.update({"method": method, "threshold": rec.threshold, "rule": rec.rule, "rule_thresholds": rec.rule_thr, "detector_used": use_det,
                 "n_test_shelves": len(ctx.test)})
    (out / "failures.json").write_text(json.dumps([f.to_dict() for f in fails], indent=1))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))

    picks = pick_examples(fails, a.per_cause, cfg["seed"])
    rows, cache = [], {}
    for k, f in enumerate(picks):
        if f.shelf not in cache: cache = {f.shelf: read_bgr(images[f.shelf])}
        p = panel(cache[f.shelf], f, ctx.gallery)
        d = out / f.cause; d.mkdir(exist_ok=True)
        cv2.imwrite(str(d / f"{k:02d}_{f.shelf}.jpg"), p)
        rows.append(p)
    if rows:
        W = max(r.shape[1] for r in rows)
        mont = np.vstack([np.pad(r, ((0, 8), (0, W - r.shape[1]), (0, 0))) for r in rows])
        cv2.imwrite(str(out / "montage.jpg"), mont, [cv2.IMWRITE_JPEG_QUALITY, 85])

    res_f = Path(cfg["paths"]["outputs"]) / "results.json"
    R = json.loads(res_f.read_text()) if res_f.exists() else {}
    R["C7"] = {**summ, "n_examples_saved": len(picks), "pass": len(picks) >= 10}
    res_f.write_text(json.dumps(R, indent=2, default=float))
    print(json.dumps(R["C7"], indent=2, default=float))
    if len(picks) < 10:
        print(f"Only {len(picks)} examples - rerun with --per-cause {a.per_cause + 2}")


if __name__ == "__main__":
    main()
