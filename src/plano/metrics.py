"""Detection metrics (A1 mAP@0.5, A2 proposal recall@0.5) and latency stats (C9)."""
from __future__ import annotations

import time

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32).reshape(-1, 4); b = np.asarray(b, np.float32).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); bb = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + bb[None, :] - inter + 1e-9)


def recall_at_iou(gt: np.ndarray, pred: np.ndarray, thr: float = 0.5) -> tuple[int, int]:
    """(# GT boxes covered by some proposal with IoU>=thr, # GT boxes)."""
    if len(gt) == 0:
        return 0, 0
    if len(pred) == 0:
        return 0, len(gt)
    return int((iou_matrix(gt, pred).max(1) >= thr).sum()), len(gt)


def average_precision(per_image: list[tuple[np.ndarray, np.ndarray, np.ndarray]], thr: float = 0.5) -> float:
    """VOC/COCO-style all-point AP for one class. per_image: [(gt_boxes, pred_boxes, pred_scores)]."""
    recs, n_gt = [], 0
    for gt, pb, ps in per_image:
        n_gt += len(gt)
        order = np.argsort(-ps)
        pb, ps = pb[order], ps[order]
        used = np.zeros(len(gt), bool)
        ious = iou_matrix(pb, gt) if len(gt) and len(pb) else np.zeros((len(pb), 0))
        for k in range(len(pb)):
            tp = 0
            if ious.shape[1]:
                j = int(np.argmax(np.where(used, -1, ious[k])))
                if ious[k, j] >= thr and not used[j]:
                    used[j] = True; tp = 1
            recs.append((ps[k], tp))
    if not recs or n_gt == 0:
        return 0.0
    recs.sort(key=lambda t: -t[0])
    tp = np.cumsum([t for _, t in recs]); fp = np.cumsum([1 - t for _, t in recs])
    rec = tp / n_gt; prec = tp / np.maximum(tp + fp, 1e-9)
    mrec = np.r_[0, rec, 1]; mpre = np.r_[0, prec, 0]
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def latency(fn, inputs: list, warmup: int = 5, runs: int = 100, sync=None) -> dict:
    """C9: mean and p95 over >= runs calls after warm-up (model loading excluded by caller)."""
    for x in inputs[:warmup]:
        fn(x)
    ts = []
    for k in range(runs):
        x = inputs[k % len(inputs)]
        if sync: sync()
        t0 = time.perf_counter(); fn(x)
        if sync: sync()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    return {"mean_s": float(ts.mean()), "p95_s": float(np.percentile(ts, 95)), "runs": runs}
