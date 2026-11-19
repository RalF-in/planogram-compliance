"""Synthetic augmentations of the single studio image (allowed by the brief):
blur, colour jitter, perspective, glare. Used to bridge the studio->shelf domain gap."""
from __future__ import annotations

import cv2
import numpy as np


def blur(img, rng):
    k = int(rng.choice([3, 5, 7]))
    return cv2.GaussianBlur(img, (k, k), 0)


def colour_jitter(img, rng):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(0.7, 1.3)
    hsv[..., 2] *= rng.uniform(0.6, 1.2)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def perspective(img, rng, strength=0.12):
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    d = strength * np.float32([w, h])
    dst = src + rng.uniform(-1, 1, size=(4, 2)).astype(np.float32) * d
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def glare(img, rng):
    h, w = img.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    r = rng.uniform(0.15, 0.4) * max(h, w)
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r ** 2))[..., None]
    out = img.astype(np.float32) + mask * rng.uniform(60, 140)
    return np.clip(out, 0, 255).astype(np.uint8)


AUGS = [blur, colour_jitter, perspective, glare]


def augment(img: np.ndarray, n: int, seed: int) -> list[np.ndarray]:
    """Return n augmented copies (each applies 2 random ops)."""
    rng = np.random.default_rng(seed)
    outs = []
    for _ in range(n):
        x = img.copy()
        for idx in rng.choice(len(AUGS), size=2, replace=False):
            x = AUGS[idx](x, rng)
        outs.append(x)
    return outs
