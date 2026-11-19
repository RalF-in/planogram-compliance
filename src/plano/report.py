"""F7 outputs: annotated image + compliance report (JSON and CSV)."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import numpy as np

COLOURS = {"correct": (60, 180, 75), "misplaced": (0, 140, 255), "unknown": (200, 0, 200),
           "extra": (0, 0, 230), "missing": (0, 0, 230)}


def annotate(img_bgr: np.ndarray, boxes: np.ndarray, labels: list[str], report) -> np.ndarray:
    out = img_bgr.copy()
    status = {s.det_index: s.status for s in report.slots if s.det_index is not None}
    for e in report.extras:
        status[e["det_index"]] = "extra"
    for i, (b, lab) in enumerate(zip(boxes.astype(int), labels)):
        st = status.get(i, "extra")
        c = COLOURS[st]
        cv2.rectangle(out, tuple(b[:2]), tuple(b[2:]), c, 3 if st != "correct" else 2)
        txt = lab.split("/")[-1] if st == "correct" else f"{st}:{lab.split('/')[-1]}"
        cv2.putText(out, txt, (b[0] + 2, b[1] + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    hdr = f"{report.planogram}  compliance {report.compliance:.1f}%  " + \
          " ".join(f"{k}={v}" for k, v in report.counts().items())
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(out, hdr, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_report(report, out_dir: Path, stem: str) -> dict[str, Path]:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    j = out_dir / f"{stem}_report.json"
    j.write_text(json.dumps(report.to_dict(), indent=2))
    c = out_dir / f"{stem}_report.csv"
    with open(c, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["row", "slot", "expected", "observed", "status", "det_index"])
        for s in report.slots:
            w.writerow([s.row, s.slot, s.expected, s.observed or "", s.status, "" if s.det_index is None else s.det_index])
        for e in report.extras:
            w.writerow([e["row"] if e["row"] is not None else "", "", "", e["observed"], "extra", e["det_index"]])
    return {"json": j, "csv": c}
