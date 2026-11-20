"""C7 error analysis: assign every failure to one cause so the report can group >= 10 examples.

Causes (one per failure, checked in this order):
  missed_detection        GT facing with no detection at IoU >= 0.5            (detector stage)
  false_detection         detection with no GT facing at IoU >= 0.5           (detector stage)
  unknown_accepted        open-set product given a gallery label               (F3 threshold)
  known_rejected          gallery product called 'unknown'                     (F3 threshold)
  confused_same_category  wrong product from the SAME category (near-identical variants / flavours)
  confused_other_category wrong product from a different category
  alignment_error         recognition correct, but the slot is not 'correct'  (F4 rows / alignment)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .metrics import iou_matrix
from .shelf import UNKNOWN

CAUSES = ["missed_detection", "false_detection", "unknown_accepted", "known_rejected",
          "confused_same_category", "confused_other_category", "alignment_error"]

# C7: one proposed fix per group (shown in the report next to each group of failure images)
FIXES = {
    "missed_detection": "Smaller tiles / higher imgsz for dense, small facings; lower conf threshold on GP-180 val.",
    "false_detection": "Raise detector conf or filter boxes by aspect ratio / shelf-row membership.",
    "unknown_accepted": "Per-category thresholds or a margin test (top-1 minus top-2 similarity) instead of one global threshold.",
    "known_rejected": "Stronger studio->shelf augmentation (glare, perspective) so true matches score higher; re-tune threshold on val.",
    "confused_same_category": "Geometric re-ranking with more SIFT features / text (OCR) cues to separate near-identical variants.",
    "confused_other_category": "Better global embedding (DINOv2 large / CLIP ensemble) or crop padding to include more of the package.",
    "alignment_error": "Better tilt correction (per-row line fit) and tuned gap penalty on GP-180 val.",
}


def category(label: str) -> str:
    """'Food/Cereals/23' -> 'Food/Cereals'."""
    return label.rsplit("/", 1)[0] if "/" in label else label


def recognition_cause(gt: str, pred: str, known: set[str]) -> str | None:
    """Cause of a recognition failure on one crop, or None if the crop is handled correctly."""
    if gt not in known:                               # open-set product: must be rejected
        return None if pred == UNKNOWN else "unknown_accepted"
    if pred == gt:
        return None
    if pred == UNKNOWN:
        return "known_rejected"
    return "confused_same_category" if category(pred) == category(gt) else "confused_other_category"


@dataclass
class Failure:
    shelf: str
    cause: str
    box: list[float]
    gt: str | None = None
    pred: str | None = None
    score: float | None = None
    top5: list = field(default_factory=list)
    note: str = ""

    def to_dict(self):
        return asdict(self)


def match_detections(gt_boxes: np.ndarray, det_boxes: np.ndarray, thr: float = 0.5):
    """Greedy one-to-one IoU matching. Returns (gt->det dict, unmatched gt idx, unmatched det idx)."""
    gt_boxes = np.asarray(gt_boxes, np.float32).reshape(-1, 4)
    det_boxes = np.asarray(det_boxes, np.float32).reshape(-1, 4)
    if len(gt_boxes) == 0 or len(det_boxes) == 0:
        return {}, list(range(len(gt_boxes))), list(range(len(det_boxes)))
    M = iou_matrix(gt_boxes, det_boxes)
    pairs, used_g, used_d = {}, set(), set()
    for g, d in sorted(zip(*np.where(M >= thr)), key=lambda t: -M[t]):
        if g in used_g or d in used_d:
            continue
        pairs[int(g)] = int(d); used_g.add(g); used_d.add(d)
    return pairs, [g for g in range(len(gt_boxes)) if g not in used_g], \
        [d for d in range(len(det_boxes)) if d not in used_d]


def analyse_shelf(name: str, gt_boxes, gt_labels, pred_labels, results, known: set[str],
                  report=None, det_boxes=None) -> list[Failure]:
    """Failures on one shelf.

    pred_labels/results are the recogniser outputs on GT crops (index-aligned with gt_boxes).
    report: ComplianceReport computed with GT boxes + predicted labels (for alignment errors).
    det_boxes: detector output (optional) for detection failures.
    """
    out = []
    gt_boxes = np.asarray(gt_boxes, np.float32).reshape(-1, 4)
    for i, (g, p, r) in enumerate(zip(gt_labels, pred_labels, results)):
        c = recognition_cause(g, p, known)
        if c:
            out.append(Failure(name, c, gt_boxes[i].tolist(), g, p, float(r[0][1]) if r else None,
                               [[l, float(s)] for l, s in r[:5]]))
    if report is not None:
        for s in report.slots:
            if s.status != "correct" and s.det_index is not None and \
                    pred_labels[s.det_index] == gt_labels[s.det_index] == s.expected:
                out.append(Failure(name, "alignment_error", gt_boxes[s.det_index].tolist(), s.expected,
                                   s.observed, note=f"row {s.row} slot {s.slot}: {s.status}"))
        # A correctly recognised product that differs from the planogram is a real shelf deviation,
        # not a model error, so it is not listed.
    if det_boxes is not None:
        _, miss, false = match_detections(gt_boxes, det_boxes)
        det_boxes = np.asarray(det_boxes, np.float32).reshape(-1, 4)
        out += [Failure(name, "missed_detection", gt_boxes[g].tolist(), gt_labels[g],
                        note=f"h={gt_boxes[g, 3] - gt_boxes[g, 1]:.0f}px") for g in miss]
        out += [Failure(name, "false_detection", det_boxes[d].tolist()) for d in false]
    return out


def summarise(failures: list[Failure]) -> dict:
    counts = {c: 0 for c in CAUSES}
    for f in failures:
        counts[f.cause] += 1
    conf = {}
    for f in failures:
        if f.cause.startswith("confused"):
            k = f"{f.gt} -> {f.pred}"
            conf[k] = conf.get(k, 0) + 1
    top = sorted(conf.items(), key=lambda t: -t[1])[:15]
    return {"counts": counts, "total": len(failures), "top_confusions": top,
            "proposed_fix": {c: FIXES[c] for c in CAUSES if counts[c]}}


def pick_examples(failures: list[Failure], per_cause: int = 3, seed: int = 437) -> list[Failure]:
    """Seeded pick of up to `per_cause` examples per cause (>= 10 overall when available)."""
    rng = np.random.default_rng(seed)
    out = []
    for c in CAUSES:
        fs = [f for f in failures if f.cause == c]
        if fs:
            idx = rng.choice(len(fs), size=min(per_cause, len(fs)), replace=False)
            out += [fs[i] for i in sorted(idx)]
    return out
