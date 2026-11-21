"""Recogniser (F2/F3/F6) and the end-to-end shelf pipeline (F1 -> F2 -> F3 -> F4 -> F7)."""
from __future__ import annotations

import time
import zlib
from pathlib import Path

import cv2
import numpy as np

from .augment import augment
from .retrieval.index import GalleryIndex, apply_threshold
from .openset import RULES, accept, openset_features
from .retrieval.local import LocalMatcher
from .shelf import UNKNOWN, check_compliance

LOCAL = {"sift", "orb"}


def read_bgr(p) -> np.ndarray:
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img


def crop(img, box, pad: float = 0.0):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = pad * (x2 - x1), pad * (y2 - y1)
    x1, y1 = int(max(0, x1 - px)), int(max(0, y1 - py))
    x2, y2 = int(min(w, x2 + px)), int(min(h, y2 + py))
    return img[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]


class Recogniser:
    def __init__(self, cfg: dict, method: str | None = None, index_dir: str | None = None):
        self.cfg = cfg
        r = cfg["retrieval"]
        self.method = method or r["method"]
        self.index_dir = Path(index_dir or cfg["paths"]["index_dir"])
        self.threshold = cfg["openset"]["threshold"]
        self.rule = cfg["openset"].get("rule", "cosine")      # E2: cosine (v1) | margin | inliers | cosine_or_inliers
        self.rule_thr: dict | None = None
        if self.threshold is None:
            self.load_openset()                                 # tuned on validation (C4)
        lc = r["local"]
        mk_local = lambda k: LocalMatcher(k, lc["ratio"], lc["ransac_reproj"], lc["min_inliers"], lc["max_features"])  # noqa
        if self.method in LOCAL:
            self.local = mk_local(self.method)
            self.embedder = self.index = None
        else:
            from .retrieval.embed import Embedder

            self.embedder = Embedder(self.method, size=r["crop_size"])
            self.index = GalleryIndex(self.method)
            needs_inl = "inliers" in RULES.get(self.rule, ())
            self.local = mk_local("sift") if (r["rerank"]["enabled"] or needs_inl) else None

    def load_openset(self):
        """Thresholds from thresholds.json: '<method>' = v1 cosine threshold, '<method>:<rule>' = E2 rule."""
        import json
        f = Path(self.cfg["paths"].get("thresholds", "artifacts/thresholds.json"))
        d = json.loads(f.read_text()) if f.exists() else {}
        self.threshold = d.get(self.method)
        self.rule_thr = d.get(f"{self.method}:{self.rule}") if self.rule != "cosine" else None
        return self

    # ---------------- indexing (F6)
    def _views(self, img, label):
        r = self.cfg["retrieval"]
        views = [img]
        if r["augment_gallery"]:
            views += augment(img, r["n_augment"], seed=zlib.crc32(label.encode()) ^ self.cfg["seed"])
        return views

    def add_sku(self, label: str, image_path) -> float:
        t0 = time.perf_counter()
        img = read_bgr(image_path)
        if self.method in LOCAL:
            self.local.remove(label); self.local.add(label, img)
        else:
            self.index.add(label, self.embedder(self._views(img, label)))
            if self.local is not None:
                self.local.remove(label); self.local.add(label, img)
        return time.perf_counter() - t0

    def remove_sku(self, label: str):
        if self.index is not None: self.index.remove(label)
        if self.local is not None: self.local.remove(label)

    def build(self, gallery: dict[str, Path], progress: bool = True):
        items = list(gallery.items())
        it = items
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(items, desc=f"index[{self.method}]")
            except ImportError:
                pass
        for label, p in it:
            self.add_sku(label, p)

    def save(self):
        self.index_dir.mkdir(parents=True, exist_ok=True)
        if self.index is not None: self.index.save(self.index_dir)
        if self.local is not None: self.local.save(self.index_dir / f"local_{self.local.kind}.pkl")

    def load(self):
        if self.index is not None: self.index = GalleryIndex.load(self.index_dir, self.method)
        if self.local is not None: self.local.load(self.index_dir / f"local_{self.local.kind}.pkl")
        return self

    def memory_bytes(self) -> int:
        return (self.index.memory_bytes() if self.index is not None else 0) + \
               (self.local.memory_bytes() if self.local is not None else 0)

    # ---------------- recognition (F2, F3)
    def topk(self, crops: list[np.ndarray], k: int | None = None) -> list[list[tuple[str, float]]]:
        k = k or self.cfg["retrieval"]["topk"]
        if self.method in LOCAL:
            return self.local.query_many(crops, topk=k)
        res = self.index.search(self.embedder(crops), topk=max(k, self.cfg["retrieval"]["rerank"]["k"]))
        if self.local is not None and self.cfg["retrieval"]["rerank"]["enabled"]:   # geometric re-ranking of near-identical variants
            pos = {l: i for i, l in enumerate(self.local.labels)}
            for n, (c, r) in enumerate(zip(crops, res)):
                cand = [pos[l] for l, _ in r if l in pos]
                inl = dict(self.local.query(c, topk=len(cand), candidates=cand))
                # keep the embedding similarity as score (threshold is on it); inliers break ties
                res[n] = sorted(r, key=lambda t: (-(inl.get(t[0], 0) >= self.local.min_inliers), -t[1]))
        return [r[:k] for r in res]

    def recognise(self, crops):
        res = self.topk(crops)
        if self.method in LOCAL:
            thr = self.threshold if self.threshold is not None else self.local.min_inliers
            labels = [UNKNOWN if (not r or r[0][1] < thr) else r[0][0] for r in res]
        elif self.rule != "cosine":
            if self.rule_thr is None:
                labels = apply_threshold(res, None)
            else:
                ok = accept(self.rule, self.rule_thr, openset_features(self, crops, res))
                labels = [r[0][0] if (r and a) else UNKNOWN for r, a in zip(res, ok)]
        else:
            labels = apply_threshold(res, self.threshold)
        return labels, res


class ShelfPipeline:
    def __init__(self, cfg: dict, detector=None, recogniser: Recogniser | None = None):
        self.cfg = cfg
        if detector is None:
            from .detect import Detector
            detector = Detector(cfg["paths"]["detector_weights"], cfg["detector"])
        self.detector = detector
        self.rec = recogniser or Recogniser(cfg).load()

    def __call__(self, img_bgr, planogram, boxes: np.ndarray | None = None):
        if boxes is None:
            boxes, _ = self.detector(img_bgr)
        crops = [crop(img_bgr, b) for b in boxes]
        labels, _ = self.rec.recognise(crops) if crops else ([], [])
        rep = check_compliance(planogram, boxes, labels, self.cfg["shelf"])
        return boxes, labels, rep
