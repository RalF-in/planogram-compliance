"""F1 class-agnostic product detector (Ultralytics YOLOv8 fine-tuned on SKU-110K) with tiled
high-resolution inference for dense, small products."""
from __future__ import annotations

import numpy as np


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros(0, int)
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]]); yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]]); yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][ov <= iou]
    return np.array(keep, int)


def tiles(h: int, w: int, tile: int, overlap: float):
    step = max(1, int(tile * (1 - overlap)))
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < h: ys.append(h - tile)
    if xs[-1] + tile < w: xs.append(w - tile)
    for y in ys:
        for x in xs:
            yield max(0, x), max(0, y)


def eval_cfg(cfg: dict) -> dict:
    """Detector settings for AP evaluation (A1): `detector.eval` overrides (conf ~0.001 so the PR curve
    is not truncated; tiling chosen on SKU-110K val). The deployed pipeline keeps `detector.conf`/`tiling`."""
    c = {**cfg}
    ev = cfg.get("eval") or {}
    if "conf" in ev: c["conf"] = ev["conf"]
    if "tiling" in ev: c["tiling"] = ev["tiling"]
    return c


class Detector:
    def __init__(self, weights: str, cfg: dict, device: str | None = None, model=None):
        if model is None:
            from ultralytics import YOLO
            model = YOLO(weights)
        self.model = model
        self.cfg = cfg
        self.device = device

    def with_cfg(self, **over) -> "Detector":
        """Same weights (no reload), different inference settings."""
        return Detector(None, {**self.cfg, **over}, self.device, model=self.model)

    def _predict(self, img):
        c = self.cfg
        r = self.model.predict(img, imgsz=c["imgsz"], conf=c["conf"], iou=c["iou_nms"], max_det=c["max_det"],
                               device=self.device, verbose=False)[0]
        return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()

    def __call__(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        c = self.cfg
        t = c.get("tiling", {})
        h, w = img_bgr.shape[:2]
        if not t.get("enabled") or max(h, w) <= t["tile"] * 1.2:
            return self._predict(img_bgr)
        b0, s0 = self._predict(img_bgr)                      # global pass for large items
        B, S = [b0], [s0]
        for x, y in tiles(h, w, t["tile"], t["overlap"]):
            b, s = self._predict(img_bgr[y:y + t["tile"], x:x + t["tile"]])
            B.append(b + np.array([x, y, x, y], np.float32)); S.append(s)
        B, S = np.concatenate(B), np.concatenate(S)
        k = nms(B, S, c["iou_nms"])
        return B[k], S[k]
