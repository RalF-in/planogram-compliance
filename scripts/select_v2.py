"""Gap-fix round (docs/CLAUDE_CODE_PROMPT_FIXES.md): every choice below is made on VALIDATION data only.

python scripts/select_v2.py det-sku   # E1.2  A1 tiling on a seeded 300-image SKU-110K val subset (conf_eval)
python scripts/select_v2.py det-gp    # E1.3  pipeline detector conf + tiling on gp180_val
python scripts/select_v2.py method    # E4    pipeline recogniser on gp180_val crops (top-1)
python scripts/select_v2.py openset   # E2    open-set unknown-score on gp180_val (tune_threshold objective)
Each writes outputs/select/<step>.json; the chosen values are then committed to configs/ + thresholds.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from evaluate import Ctx, recogniser, topk_acc  # noqa: E402
from plano import data, splits  # noqa: E402
from plano.config import load_config, seed_everything  # noqa: E402
from plano.errors import match_detections  # noqa: E402
from plano.metrics import average_precision, recall_at_iou  # noqa: E402
from plano.openset import RULES, openset_features, tune_rule  # noqa: E402
from plano.pipeline import read_bgr  # noqa: E402

TILINGS = {"off": {"enabled": False, "tile": 1024, "overlap": 0.2},
           "tile1024": {"enabled": True, "tile": 1024, "overlap": 0.2},
           "tile2048": {"enabled": True, "tile": 2048, "overlap": 0.2}}


def save(ctx, name, d):
    out = Path(ctx.cfg["paths"]["outputs"]) / "select"; out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(d, indent=2, default=float))
    print(json.dumps(d, indent=2, default=float))
    return d


def det_sku(ctx, n=300):
    P = ctx.cfg["paths"]
    names = splits.read_split(Path(P["splits"]) / "sku110k_val.txt")
    names = sorted(np.random.default_rng(ctx.cfg["seed"]).choice(names, min(n, len(names)), replace=False).tolist())
    sku = data.read_sku110k_csv(Path(P["sku110k"]) / "annotations/annotations_val.csv")
    conf = ctx.cfg["detector"]["eval"]["conf"]
    res = {}
    for k, t in TILINGS.items():
        d = ctx.detector.with_cfg(conf=conf, tiling=t)
        per = []
        for nm in names:
            b, s = d(read_bgr(Path(P["sku110k"]) / "images" / nm))
            per.append((sku[nm]["boxes"], b, s))
        res[k] = average_precision(per, 0.5)
        print(k, res[k], flush=True)
    best = max(res, key=res.get)
    return save(ctx, "det_sku", {"split": "sku110k_val", "n_images": len(names), "seed": ctx.cfg["seed"],
                                 "conf_eval": conf, "AP50": res, "chosen": best, "tiling": TILINGS[best]})


def det_gp(ctx, grid=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4)):
    """Max recall@0.5 on gp180_val s.t. false detections/shelf <= v1 (conf 0.25, tile 1024).
    Boxes are predicted once per tiling at the lowest conf and filtered: greedy NMS keeps a box iff no
    higher-scored kept box overlaps it, so filtering after NMS equals predicting at the higher conf."""
    shelves = [(ctx.ann(n), read_bgr(ctx.ann(n).image_path)) for n in ctx.val]
    rows = []
    for k, t in TILINGS.items():
        d = ctx.detector.with_cfg(conf=min(grid), tiling=t)
        preds = [d(img) for _, img in shelves]
        for c in grid:
            hit = tot = fd = 0
            for (a, _), (b, s) in zip(shelves, preds):
                b = b[s >= c]
                h, n = recall_at_iou(a.boxes, b, 0.5); hit += h; tot += n
                fd += len(match_detections(a.boxes, b, 0.5)[2])
            rows.append({"tiling": k, "conf": c, "recall50_pct": 100 * hit / tot, "false_det_per_shelf": fd / len(shelves)})
            print(rows[-1], flush=True)
    v1 = next(r for r in rows if r["tiling"] == "tile1024" and abs(r["conf"] - 0.25) < 1e-9)
    ok = [r for r in rows if r["false_det_per_shelf"] <= v1["false_det_per_shelf"] + 1e-9]
    best = max(ok, key=lambda r: (r["recall50_pct"], -r["false_det_per_shelf"]))
    return save(ctx, "det_gp", {"split": "gp180_val", "n_shelves": len(shelves), "v1": v1, "grid": rows,
                                "rule": "max recall@0.5 s.t. false detections/shelf <= v1", "chosen": best,
                                "tiling": TILINGS[best["tiling"]]})


def method(ctx):
    crops, labels = ctx.gt_crops(ctx.val)
    res = {}
    for m, rr in (("dinov2", False), ("dinov2", True), ("clip", False), ("clip", True)):
        rec = recogniser(ctx, m, "all", rerank=rr)
        t1, t5 = topk_acc(rec.topk(crops), labels)
        res[f"{m}{'+sift_rerank' if rr else ''}"] = {"method": m, "rerank": rr, "top1": t1, "top5": t5}
        print(m, rr, t1, t5, flush=True)
    best = max(res, key=lambda k: res[k]["top1"])
    return save(ctx, "method", {"split": "gp180_val", "n_crops": len(crops), "results": res, "chosen": best,
                                **{k: res[best][k] for k in ("method", "rerank")}})


def openset(ctx, method_name, rerank):
    rec = recogniser(ctx, method_name, "known", rerank=rerank)
    crops, labels = ctx.gt_crops(ctx.val)
    res = rec.topk(crops)
    F = openset_features(rec, crops, res)
    k = np.array([l in ctx.known for l in labels])
    correct = np.array([bool(r) and r[0][0] == l for r, l in zip(res, labels)])
    drop = ctx.cfg["openset"]["target_known_drop_pp"]
    out = {r: tune_rule(r, {f: v[k] for f, v in F.items()}, correct[k], {f: v[~k] for f, v in F.items()}, drop)
           for r in RULES}
    best = max(out, key=lambda r: (out[r]["unknown_rejected"], -out[r]["drop_pp"]))
    return save(ctx, "openset", {"split": "gp180_val", "method": method_name, "rerank": rerank,
                                 "n_known": int(k.sum()), "n_unknown": int((~k).sum()), "max_drop_pp": drop,
                                 "rules": out, "chosen": best, "thresholds": out[best]["thresholds"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["det-sku", "det-gp", "method", "openset"])
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config); seed_everything(cfg["seed"])
    ctx = Ctx(cfg)
    if a.step == "det-sku": det_sku(ctx)
    elif a.step == "det-gp": det_gp(ctx)
    elif a.step == "method": method(ctx)
    else: openset(ctx, cfg["retrieval"]["method"], cfg["retrieval"]["rerank"]["enabled"])


if __name__ == "__main__":
    main()
