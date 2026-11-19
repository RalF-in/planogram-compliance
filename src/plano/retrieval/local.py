"""F2(a) classical baseline (C5): SIFT/ORB + Lowe ratio test + RANSAC homography verification.
Score = number of RANSAC inliers. Also used for F3 geometric re-ranking of top-k candidates."""
from __future__ import annotations

import pickle
from pathlib import Path

import cv2
import numpy as np


class LocalMatcher:
    def __init__(self, kind: str = "sift", ratio: float = 0.75, ransac_reproj: float = 5.0,
                 min_inliers: int = 8, max_features: int = 1000, max_side: int = 400):
        self.kind = kind
        self.ratio, self.reproj, self.min_inliers, self.max_side = ratio, ransac_reproj, min_inliers, max_side
        if kind == "sift":
            self.det = cv2.SIFT_create(nfeatures=max_features)
            self.norm = cv2.NORM_L2
        elif kind == "orb":
            self.det = cv2.ORB_create(nfeatures=max_features)
            self.norm = cv2.NORM_HAMMING
        else:
            raise ValueError(kind)
        self.bf = cv2.BFMatcher(self.norm)
        self.labels: list[str] = []
        self.feats: list[tuple[np.ndarray, np.ndarray]] = []   # (pts Nx2, desc)

    def _prep(self, img):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        s = self.max_side / max(g.shape[:2])
        if s < 1:
            g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return g

    def describe(self, img):
        kps, desc = self.det.detectAndCompute(self._prep(img), None)
        pts = np.float32([k.pt for k in kps]) if kps else np.zeros((0, 2), np.float32)
        return pts, desc

    def add(self, label: str, img: np.ndarray):
        self.labels.append(label)
        self.feats.append(self.describe(img))

    def remove(self, label: str):
        keep = [i for i, l in enumerate(self.labels) if l != label]
        self.labels = [self.labels[i] for i in keep]
        self.feats = [self.feats[i] for i in keep]

    def inliers(self, q, g) -> int:
        (qp, qd), (gp, gd) = q, g
        if qd is None or gd is None or len(qd) < 2 or len(gd) < 2:
            return 0
        good = []
        for pair in self.bf.knnMatch(qd, gd, k=2):
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance:
                good.append(pair[0])
        if len(good) < 4:
            return 0
        src = qp[[m.queryIdx for m in good]]
        dst = gp[[m.trainIdx for m in good]]
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.reproj)
        return int(mask.sum()) if mask is not None else 0

    def query(self, img, topk: int = 5, candidates: list[int] | None = None):
        """Returns [(label, inliers)] sorted desc. Unknown if best < min_inliers (open-set)."""
        q = self.describe(img)
        idx = candidates if candidates is not None else range(len(self.labels))
        scores = [(self.labels[i], self.inliers(q, self.feats[i])) for i in idx]
        scores.sort(key=lambda t: -t[1])
        return scores[:topk]

    def memory_bytes(self) -> int:
        return sum(p.nbytes + (d.nbytes if d is not None else 0) for p, d in self.feats)

    def save(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"kind": self.kind, "labels": self.labels, "feats": self.feats}, f)

    def load(self, path: Path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        assert d["kind"] == self.kind
        self.labels, self.feats = d["labels"], d["feats"]
        return self
