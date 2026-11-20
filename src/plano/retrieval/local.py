"""F2(a) classical baseline (C5): SIFT/ORB + Lowe ratio test + RANSAC homography verification.
Score = number of RANSAC inliers. Also used for F3 geometric re-ranking of top-k candidates.

Full-gallery queries use ONE global descriptor index over all gallery descriptors (SIFT: FLANN
KD-tree, ORB: FLANN LSH). Each query descriptor votes for the product owning its nearest gallery
descriptor if it passes the ratio test against the nearest descriptor of a DIFFERENT product
(near-identical variants of one product would otherwise cancel each other). The `shortlist`
most-voted products are verified with a RANSAC homography and ranked by inlier count.
`query_many` spreads queries over all CPU cores (fork workers share the index copy-on-write).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

_WORKER: "LocalMatcher | None" = None   # set in the parent before forking query workers


def _worker_query(args):
    img, topk = args
    return _WORKER.query(img, topk=topk)


class LocalMatcher:
    def __init__(self, kind: str = "sift", ratio: float = 0.75, ransac_reproj: float = 5.0,
                 min_inliers: int = 8, max_features: int = 1000, max_side: int = 400,
                 shortlist: int = 10, knn: int = 5):
        self.kind = kind
        self.ratio, self.reproj, self.min_inliers, self.max_side = ratio, ransac_reproj, min_inliers, max_side
        self.shortlist, self.knn = shortlist, knn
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
        self._flann = None
        self._owner = None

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
        self._flann = None

    def remove(self, label: str):
        keep = [i for i, l in enumerate(self.labels) if l != label]
        self.labels = [self.labels[i] for i in keep]
        self.feats = [self.feats[i] for i in keep]
        self._flann = None

    # ------------------------------------------------------------- global descriptor index
    def _build_global(self):
        descs, owner = [], []
        for i, (_, d) in enumerate(self.feats):
            if d is not None and len(d):
                descs.append(d); owner.append(np.full(len(d), i, np.int32))
        if not descs:
            self._flann, self._owner = None, np.zeros(0, np.int32)
            return
        D = np.concatenate(descs)
        if self.kind == "sift":
            params = dict(algorithm=1, trees=5)                                   # FLANN KD-tree
            D = D.astype(np.float32)
        else:
            params = dict(algorithm=6, table_number=6, key_size=12, multi_probe_level=1)   # FLANN LSH
        self._flann = cv2.flann_Index(D, params)
        self._owner = np.concatenate(owner)
        self._ndesc = len(D)

    def _vote(self, qd) -> list[int]:
        """Product indices with the most ratio-test votes (at most `shortlist`)."""
        if self._flann is None:
            self._build_global()
        if self._flann is None or qd is None or len(qd) == 0:
            return []
        q = qd.astype(np.float32) if self.kind == "sift" else qd
        k = min(self.knn, self._ndesc)
        idx, dist = self._flann.knnSearch(q, k, params={"checks": 64} if self.kind == "sift" else {})
        idx = np.asarray(idx).reshape(len(q), k)
        dist = np.asarray(dist, np.float64).reshape(len(q), k)
        if self.kind == "sift":
            dist = np.sqrt(np.maximum(dist, 0))     # FLANN KD-tree returns squared L2
        votes = Counter()
        for row_i, row_d in zip(idx, dist):
            if row_i[0] < 0:
                continue
            own = self._owner[row_i]
            other = np.nonzero(own != own[0])[0]
            if len(other) and row_d[0] >= self.ratio * row_d[other[0]]:
                continue                            # ambiguous between two products
            votes[int(own[0])] += 1
        return [i for i, _ in votes.most_common(self.shortlist)]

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
        """Returns [(label, inliers)] sorted desc. Unknown if best < min_inliers (open-set).

        candidates=None: global voting shortlist, then RANSAC. Given candidates (re-ranking of an
        embedding top-k): RANSAC on exactly those."""
        q = self.describe(img)
        idx = candidates if candidates is not None else self._vote(q[1])
        scores = [(self.labels[i], self.inliers(q, self.feats[i])) for i in idx]
        scores.sort(key=lambda t: -t[1])
        return scores[:topk]

    def query_many(self, imgs, topk: int = 5, workers: int | None = None):
        """query() for many crops in parallel (fork workers share the global index)."""
        global _WORKER
        if self._flann is None:
            self._build_global()
        workers = workers or os.cpu_count() or 1
        if workers <= 1 or len(imgs) < 2:
            return [self.query(i, topk=topk) for i in imgs]
        if sys.platform == "darwin" or "fork" not in mp.get_all_start_methods():
            # macOS: fork() after the ObjC/Swift runtime has started crashes the children
            # ("may have been in progress in another thread when fork() was called"), so use threads;
            # OpenCV releases the GIL inside detect/knnSearch/knnMatch/findHomography.
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(workers) as ex:
                return list(ex.map(lambda i: self.query(i, topk=topk), imgs))
        _WORKER = self
        cv2.setNumThreads(1)
        try:
            with mp.get_context("fork").Pool(workers) as pool:
                return pool.map(_worker_query, [(i, topk) for i in imgs], chunksize=4)
        finally:
            _WORKER = None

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
        self._flann = None
        return self
