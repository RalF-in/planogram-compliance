"""Config loading + seeding helpers."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import yaml


def load_config(path: str | os.PathLike = "configs/default.yaml", overrides: dict | None = None) -> dict:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    for k, v in (overrides or {}).items():
        node = cfg
        keys = k.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = v
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
