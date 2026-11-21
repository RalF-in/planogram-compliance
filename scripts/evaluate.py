"""One command that reproduces every number in the report (C10).

python scripts/evaluate.py --task all            # A1..A6 + ablations -> outputs/results.json
python scripts/evaluate.py --task tune           # choose open-set threshold on VALIDATION only
python scripts/evaluate.py --task a3 --methods sift orb resnet50 dinov2 clip
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data, splits  # noqa: E402
from plano.config import load_config, seed_everything  # noqa: E402
from plano.inject import inject, score_injection  # noqa: E402
from plano.metrics import average_precision, latency, recall_at_iou  # noqa: E402
from plano.pipeline import LOCAL, Recogniser, ShelfPipeline, crop, read_bgr  # noqa: E402
from plano.retrieval.index import tune_threshold  # noqa: E402
from plano.shelf import UNKNOWN, check_compliance  # noqa: E402


class Ctx:
    def __init__(self, cfg):
        self.cfg, P = cfg, cfg["paths"]
        sp = Path(P["splits"])
        self.val = splits.read_split(sp / "gp180_val.txt")
        self.test = splits.read_split(sp / "gp180_test.txt")
        self.known = set(splits.read_split(sp / "gallery_known.txt"))
        self.unknown = set(splits.read_split(sp / "gallery_unknown.txt"))
        self.gallery = data.list_gallery(P["grozi"])
        self.ann = lambda n: data.read_gp180_annotation(Path(P["gp180_ann"]) / f"{n}.csv", P["grozi"])
        self.plano = lambda n: data.read_tonioni_planogram(Path(P["gp180_plano"]) / f"{n}.json")
        self._det = None

    @property
    def detector(self):
        if self._det is None:
            from plano.detect import Detector
            self._det = Detector(self.cfg["paths"]["detector_weights"], self.cfg["detector"])
        return self._det

    def gt_crops(self, names, limit=None):
        crops, labels = [], []
        for n in names:
            a = self.ann(n)
            img = read_bgr(a.image_path)
            for b, l in zip(a.boxes, a.labels):
                if l in self.gallery:
                    crops.append(crop(img, b)); labels.append(l)
        return (crops[:limit], labels[:limit]) if limit else (crops, labels)


def recogniser(ctx, method, products, aug=None, rerank=None):
    cfg = json.loads(json.dumps(ctx.cfg))
    if aug is not None: cfg["retrieval"]["augment_gallery"] = aug
    if rerank is not None: cfg["retrieval"]["rerank"]["enabled"] = rerank
    cfg["openset"]["threshold"] = None
    tag = f"{method}_aug{int(cfg['retrieval']['augment_gallery'])}_rr{int(cfg['retrieval']['rerank']['enabled'])}_{products}"
    d = Path(f"artifacts/eval_index/{tag}")
    if not d.exists() and "_rr0_" in tag and Path(str(d).replace("_rr0_", "_rr1_")).exists():
        d = Path(str(d).replace("_rr0_", "_rr1_"))   # same embedding index; re-ranking is simply not used
    rec = Recogniser(cfg, method, index_dir=str(d))
    try:
        rec.load()
    except (FileNotFoundError, OSError):
        keep = ctx.known if products == "known" else set(ctx.gallery)
        rec.build({k: v for k, v in ctx.gallery.items() if k in keep}); rec.save()
    rec.threshold = None; rec.rule_thr = None      # open-set off unless the caller loads it (rec.load_openset())
    return rec


def topk_acc(res, labels):
    t1 = np.mean([bool(r) and r[0][0] == l for r, l in zip(res, labels)])
    t5 = np.mean([l in [x for x, _ in r[:5]] for r, l in zip(res, labels)])
    return 100 * t1, 100 * t5


# --------------------------------------------------------------------------- tasks
def a1(ctx):
    sku = data.read_sku110k_csv(Path(ctx.cfg["paths"]["sku110k"]) / "annotations/annotations_test.csv")
    names = splits.read_split(Path(ctx.cfg["paths"]["splits"]) / "sku110k_test.txt")
    from plano.detect import eval_cfg
    ev = eval_cfg(ctx.cfg["detector"])
    det = ctx.detector.with_cfg(conf=ev["conf"], tiling=ev["tiling"])   # E1: conf_eval + val-chosen tiling
    per = []
    for n in names:
        b, s = det(read_bgr(Path(ctx.cfg["paths"]["sku110k"]) / "images" / n))
        per.append((sku[n]["boxes"], b, s))
    ap = average_precision(per, 0.5)
    return {"A1_mAP50": ap, "n_images": len(names), "conf": ev["conf"], "tiling": ev["tiling"], "pass": ap >= 0.80}


def a2(ctx):
    hit = tot = 0
    for n in ctx.test:
        a = ctx.ann(n)
        b, _ = ctx.detector(read_bgr(a.image_path))
        h, t = recall_at_iou(a.boxes, b, 0.5); hit += h; tot += t
    r = 100 * hit / max(tot, 1)
    return {"A2_recall50_pct": r, "gt_boxes": tot, "pass": r >= 85}


def crop_subset(n_total, max_crops, seed):
    """Seeded subset of crop indices, identical for every method (runtime guard for SIFT/ORB)."""
    if not max_crops or max_crops >= n_total:
        return list(range(n_total))
    return sorted(np.random.default_rng(seed).choice(n_total, max_crops, replace=False).tolist())


def a3(ctx, methods, max_crops=None):
    crops, labels = ctx.gt_crops(ctx.test)
    idx = crop_subset(len(crops), max_crops, ctx.cfg["seed"])
    out, full = {}, {}
    for m in methods:
        rec = recogniser(ctx, m, "all")
        c, l = [crops[i] for i in idx], [labels[i] for i in idx]
        t0 = time.perf_counter(); res = rec.topk(c); dt = (time.perf_counter() - t0) / max(len(c), 1)
        t1, t5 = topk_acc(res, l)
        out[m] = {"top1": t1, "top5": t5, "latency_ms_per_crop": 1000 * dt, "index_MB": rec.memory_bytes() / 1e6}
        if len(idx) < len(crops) and m not in LOCAL:   # embeddings are cheap: also report all test crops
            t1f, t5f = topk_acc(rec.topk(crops), labels)
            full[m] = {"top1": t1f, "top5": t5f}
    best = max(out, key=lambda m: out[m]["top1"])
    r = {"A3": out, "best": best, "n_crops": len(idx), "n_test_crops": len(crops),
         "max_crops": max_crops, "subset_seed": ctx.cfg["seed"],
         "pass": out[best]["top1"] >= 65 and out[best]["top5"] >= 85}
    if full:
        r["A3_all_test_crops_embedding_methods"] = full
    return r


def merge_a3(old, new):
    """Methods can be run in separate invocations (e.g. sift/orb, then embeddings) on the same crops."""
    if not old or old.get("n_crops") != new["n_crops"] or old.get("max_crops") != new["max_crops"]:
        return new
    out = {**old, **new, "A3": {**old["A3"], **new["A3"]}}
    if "A3_all_test_crops_embedding_methods" in old or "A3_all_test_crops_embedding_methods" in new:
        out["A3_all_test_crops_embedding_methods"] = {**old.get("A3_all_test_crops_embedding_methods", {}),
                                                     **new.get("A3_all_test_crops_embedding_methods", {})}
    best = max(out["A3"], key=lambda m: out["A3"][m]["top1"])
    out["best"] = best
    out["pass"] = out["A3"][best]["top1"] >= 65 and out["A3"][best]["top5"] >= 85
    return out


def openset_scores(ctx, rec, names):
    crops, labels = ctx.gt_crops(names)
    res = rec.topk(crops)
    k = np.array([l in ctx.known for l in labels])
    s = np.array([r[0][1] if r else -1 for r in res])
    correct = np.array([bool(r) and r[0][0] == l for r, l in zip(res, labels)])
    return s[k], correct[k], s[~k]


def tune(ctx, method):
    rec = recogniser(ctx, method, "known")
    ks, kc, us = openset_scores(ctx, rec, ctx.val)
    best = tune_threshold(ks, kc, us, ctx.cfg["openset"]["target_known_drop_pp"])
    f = Path(ctx.cfg["paths"]["thresholds"]); f.parent.mkdir(parents=True, exist_ok=True)
    d = json.loads(f.read_text()) if f.exists() else {}
    d[method] = best["threshold"]; f.write_text(json.dumps(d, indent=2))
    return {"tuned_on": "gp180_val", "method": method, **best}


def a4(ctx, method):
    """Open-set on test with the rule + thresholds chosen on gp180_val (v1: cosine; E2: openset.rule)."""
    from plano.openset import accept, openset_features
    rec = recogniser(ctx, method, "known").load_openset()
    rule = rec.rule
    thr = {"t_cos": rec.threshold} if rule == "cosine" else rec.rule_thr
    crops, labels = ctx.gt_crops(ctx.test)
    res = rec.topk(crops)
    F = openset_features(rec, crops, res) if rule != "cosine" else {"cos": np.array([r[0][1] if r else -1 for r in res])}
    k = np.array([l in ctx.known for l in labels])
    kc = np.array([bool(r) and r[0][0] == l for r, l in zip(res, labels)])[k]
    ok = accept(rule, thr, F)
    base = 100 * kc.mean(); after = 100 * (kc & ok[k]).mean(); rej = 100 * (~ok[~k]).mean()
    return {"rule": rule, "thresholds": thr, "threshold": thr.get("t_cos"), "unknown_rejected_pct": rej,
            "known_top1_before": base, "known_top1_after": after, "drop_pp": base - after,
            "n_unknown_crops": int((~k).sum()), "pass": rej >= 70 and base - after <= 5}


A5_EXCLUDE = ("s1_29", "s3_2")   # planogram differs from the shelf's GT label multiset (sanity check)


def _a5_summary(rows, boxes):
    agg = {k: sum(r[k] for r in rows) for k in ("violations", "detected", "unchanged", "false_alarms")}
    dr = 100 * agg["detected"] / max(agg["violations"], 1); fa = 100 * agg["false_alarms"] / max(agg["unchanged"], 1)
    return {**agg, "n_shelves": len(rows), "detection_pct": dr, "false_alarm_pct": fa, "boxes": boxes,
            "pass": dr >= 80 and fa <= 10}


def a5(ctx, method, use_detector=False, oracle=False):
    """oracle=True: GT boxes + GT labels (perfect recognition) -> isolates alignment/scoring (E3.2).
    Injection rates/seeds are identical across variants (same rng sequence over the same shelves)."""
    rec = None if oracle else recogniser(ctx, method, "all").load_openset()
    I = ctx.cfg["inject"]; rng = np.random.default_rng(ctx.cfg["seed"])
    per = {}
    for n in ctx.test:
        a, p = ctx.ann(n), ctx.plano(n)
        img = read_bgr(a.image_path)
        boxes = ctx.detector(img)[0] if use_detector else a.boxes
        labels = list(a.labels) if oracle else rec.recognise([crop(img, b) for b in boxes])[0]
        row = {"violations": 0, "detected": 0, "unchanged": 0, "false_alarms": 0}
        for v in range(I["n_variants"]):
            inj = inject(p, float(rng.uniform(I["rate_min"], I["rate_max"])), seed=zlib.crc32(f"{n}:{v}".encode()),
                         catalogue=sorted(ctx.gallery), ops=I["ops"])
            sc = score_injection(inj, check_compliance(inj.planogram, boxes, labels, ctx.cfg["shelf"]))
            for k in row: row[k] += sc[k]
        per[n] = row
    tag = "gt_oracle_labels" if oracle else ("detector" if use_detector else "gt")
    out = _a5_summary(list(per.values()), tag)
    out["excl_s1_29_s3_2"] = _a5_summary([r for n, r in per.items() if n not in A5_EXCLUDE], tag)
    if not oracle:
        out["rule"] = rec.rule
    out["per_shelf"] = per
    return out


def a6(ctx, method, device_note):
    pipe = ShelfPipeline(ctx.cfg, ctx.detector, recogniser(ctx, method, "all").load_openset())   # deployed: rule on
    items = [(read_bgr(ctx.ann(n).image_path), ctx.plano(n)) for n in ctx.test[:20]]
    sync = None
    try:
        import torch
        if torch.cuda.is_available(): sync = torch.cuda.synchronize
    except ImportError:
        pass
    lat = latency(lambda x: pipe(*x), items, warmup=5, runs=100, sync=sync)
    some = sorted(ctx.unknown)[:5]
    t = [pipe.rec.add_sku(s, ctx.gallery[s]) for s in some]
    return {"hardware": device_note, "shelf_latency": lat, "add_sku_s_max": max(t),
            "pass": lat["mean_s"] <= 5 and max(t) <= 30}


def ablations(ctx, method):
    """C6: gallery augmentation on/off, geometric re-ranking on/off (recognition, GT crops, test)."""
    crops, labels = ctx.gt_crops(ctx.test)
    rows = []
    for aug in (True, False):
        for rr in (True, False):
            rec = recogniser(ctx, method, "all", aug=aug, rerank=rr)
            t1, t5 = topk_acc(rec.topk(crops), labels)
            rows.append({"augment": aug, "rerank": rr, "top1": t1, "top5": t5})
    return rows


def a5_variants(ctx, method, gt_only=False):
    """A5 with GT boxes and, unless gt_only (CPU machines without detector weights), with detector boxes."""
    out = {"gt_boxes": a5(ctx, method, False), "gt_oracle": a5(ctx, method, False, oracle=True)}
    if not gt_only:
        out["detector"] = a5(ctx, method, True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--task", default="all", choices=["all", "a1", "a2", "a3", "tune", "a4", "a5", "a6", "ablations"])
    ap.add_argument("--methods", nargs="+", default=["sift", "orb", "resnet50", "dinov2", "clip"])
    ap.add_argument("--hardware", default="Colab T4")
    ap.add_argument("--gt-only", action="store_true", help="a5: ground-truth boxes only (no detector)")
    ap.add_argument("--max-crops", type=int, default=None,
                    help="a3: seeded subset of N test crops, the same subset for ALL methods (SIFT/ORB runtime)")
    a = ap.parse_args()
    cfg = load_config(a.config); seed_everything(cfg["seed"])
    ctx = Ctx(cfg)
    out_f = Path(cfg["paths"]["outputs"]) / "results.json"; out_f.parent.mkdir(parents=True, exist_ok=True)
    R = json.loads(out_f.read_text()) if out_f.exists() else {}
    m = cfg["retrieval"]["method"]
    todo = ["a1", "a2", "a3", "tune", "a4", "a5", "a6", "ablations"] if a.task == "all" else [a.task]
    for t in todo:
        print(f"== {t}")
        if t == "a1": R[t] = a1(ctx)
        elif t == "a2": R[t] = a2(ctx)
        elif t == "a3": R[t] = merge_a3(R.get(t), a3(ctx, a.methods, a.max_crops))
        elif t == "tune": R[t] = tune(ctx, m)
        elif t == "a4": R[t] = a4(ctx, m)
        elif t == "a5": R[t] = {**R.get(t, {}), **a5_variants(ctx, m, a.gt_only)}
        elif t == "a6": R[f"a6_{a.hardware}"] = R[t] = a6(ctx, m, a.hardware)
        elif t == "ablations": R[t] = ablations(ctx, m)
        print(json.dumps(R[t], indent=2, default=float))
        # merge into the file as it is NOW (several evaluate runs may share it), plus a per-task copy
        changed = {k: R[k] for k in ([t, f"a6_{a.hardware}"] if t == "a6" else [t])}
        disk = json.loads(out_f.read_text()) if out_f.exists() else {}
        disk.update(changed); R = disk
        out_f.write_text(json.dumps(R, indent=2, default=float))
        parts = out_f.parent / "results_parts"; parts.mkdir(exist_ok=True)
        (parts / f"{t if t != 'a6' else 'a6_' + a.hardware.replace(' ', '_')}.json").write_text(
            json.dumps(changed, indent=2, default=float))


if __name__ == "__main__":
    main()
