"""F2(b,c) global embeddings: ResNet-50 (CNN, ImageNet), DINOv2 ViT-S/14 (self-supervised),
CLIP ViT-B/32 (vision-language). No classifier is trained (project constraint)."""
from __future__ import annotations

import numpy as np

_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def letterbox(img_bgr: np.ndarray, size: int) -> np.ndarray:
    """Pad to square (keeps aspect ratio of tall/narrow packages) then resize."""
    import cv2

    h, w = img_bgr.shape[:2]
    s = max(h, w)
    canvas = np.full((s, s, 3), 127, np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img_bgr
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


class Embedder:
    def __init__(self, method: str = "dinov2", device: str | None = None, size: int = 224):
        import torch

        self.torch = torch
        self.method = method
        if device is None:  # CUDA (Kaggle/Colab) > Apple MPS (local Mac) > CPU
            mps = getattr(torch.backends, "mps", None)
            device = "cuda" if torch.cuda.is_available() else ("mps" if mps and mps.is_available() else "cpu")
        self.device = device
        self.size = size
        self.mean, self.std = _MEAN, _STD
        if method == "resnet50":
            import torchvision

            m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
            m.fc = torch.nn.Identity()
            self.model = m
        elif method == "dinov2":
            self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True, skip_validation=True)
        elif method == "clip":
            import open_clip

            m, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
            self.model = m.visual
            self.mean, self.std = _CLIP_MEAN, _CLIP_STD
        else:
            raise ValueError(method)
        self.model.eval().to(self.device)

    def _to_tensor(self, imgs_bgr):
        arr = np.stack([letterbox(i, self.size)[..., ::-1] for i in imgs_bgr]).astype(np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return self.torch.from_numpy(arr.transpose(0, 3, 1, 2)).to(self.device)

    def __call__(self, imgs_bgr: list[np.ndarray], batch: int = 64) -> np.ndarray:
        outs = []
        with self.torch.inference_mode():
            for k in range(0, len(imgs_bgr), batch):
                x = self._to_tensor(imgs_bgr[k:k + batch])
                f = self.model(x).float()
                f = self.torch.nn.functional.normalize(f, dim=1)
                outs.append(f.cpu().numpy())
        return np.concatenate(outs) if outs else np.zeros((0, 1), np.float32)
