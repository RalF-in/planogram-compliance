"""Gallery index (cosine k-NN) with F6 add-a-SKU and F3 open-set rejection.

Each product contributes 1 studio embedding + n augmented embeddings; product score is the max
similarity over its entries. Stored as .npz (embeddings, labels) so add/remove is cheap."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..shelf import UNKNOWN


class GalleryIndex:
    def __init__(self, method: str):
        self.method = method
        self.emb = np.zeros((0, 0), np.float32)
        self.labels: list[str] = []

    def __len__(self):
        return len(set(self.labels))

    def add(self, label: str, vectors: np.ndarray):
        vectors = np.asarray(vectors, np.float32).reshape(len(vectors), -1)
        self.remove(label)
        self.emb = vectors if self.emb.size == 0 else np.vstack([self.emb, vectors])
        self.labels += [label] * len(vectors)

    def remove(self, label: str):
        if label not in self.labels:
            return
        keep = np.array([l != label for l in self.labels])
        self.emb = self.emb[keep]
        self.labels = [l for l, k in zip(self.labels, keep) if k]

    def search(self, q: np.ndarray, topk: int = 5) -> list[list[tuple[str, float]]]:
        """Per query: [(label, sim)] for the top-k distinct products."""
        sims = np.asarray(q, np.float32) @ self.emb.T
        lab = np.array(self.labels)
        uniq, inv = np.unique(lab, return_inverse=True)
        out = []
        for row in sims:
            best = np.full(len(uniq), -np.inf, np.float32)
            np.maximum.at(best, inv, row)
            order = np.argsort(-best)[:topk]
            out.append([(str(uniq[i]), float(best[i])) for i in order])
        return out

    def memory_bytes(self) -> int:
        return int(self.emb.nbytes)

    def save(self, d: Path):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(d / f"{self.method}.npz", emb=self.emb, labels=np.array(self.labels))
        (d / f"{self.method}.json").write_text(json.dumps({"method": self.method, "n_products": len(self),
                                                           "n_vectors": len(self.labels)}))

    @staticmethod
    def load(d: Path, method: str) -> "GalleryIndex":
        z = np.load(Path(d) / f"{method}.npz", allow_pickle=False)
        g = GalleryIndex(method)
        g.emb, g.labels = z["emb"], [str(x) for x in z["labels"]]
        return g


def apply_threshold(results: list[list[tuple[str, float]]], thr: float | None) -> list[str]:
    """F3: label 'unknown' when the best similarity is below the threshold."""
    return [UNKNOWN if (thr is not None and (not r or r[0][1] < thr)) else r[0][0] for r in results]


def tune_threshold(known_scores: np.ndarray, known_correct: np.ndarray, unknown_scores: np.ndarray,
                   max_drop_pp: float = 5.0) -> dict:
    """Pick the threshold (on VALIDATION data only, C4) that maximises unknown rejection subject to
    known-product top-1 dropping by <= max_drop_pp percentage points (A4)."""
    base = 100.0 * known_correct.mean()
    best = {"threshold": None, "unknown_rejected": 0.0, "known_top1": base, "drop_pp": 0.0}
    for t in np.unique(np.r_[known_scores, unknown_scores]):
        top1 = 100.0 * (known_correct & (known_scores >= t)).mean()
        rej = 100.0 * (unknown_scores < t).mean()
        if base - top1 <= max_drop_pp and rej > best["unknown_rejected"]:
            best = {"threshold": float(t), "unknown_rejected": rej, "known_top1": top1, "drop_pp": base - top1}
    return best
