"""Fixed, hashed split files (C4) and the seeded open-set gallery split."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path


def sha256_of_list(items: list[str]) -> str:
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


def write_split(path: Path, items: list[str]) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(items) + "\n")
    digest = sha256_of_list(items)
    path.with_suffix(path.suffix + ".sha256").write_text(f"{digest}  {path.name}\n")
    return digest


def read_split(path: Path, verify: bool = True) -> list[str]:
    path = Path(path)
    items = [l for l in path.read_text().splitlines() if l.strip()]
    if verify:
        sha = path.with_suffix(path.suffix + ".sha256")
        if sha.exists():
            expected = sha.read_text().split()[0]
            got = sha256_of_list(items)
            if got != expected:
                raise RuntimeError(f"split {path} was modified after commit ({got} != {expected})")
    return items


def gp180_val_test(names: list[str], n_val: int, n_test: int, seed: int) -> tuple[list[str], list[str]]:
    """Seeded 20/50 split of the 70 GP-180 planogram shelves (brief)."""
    names = sorted(names)
    rng = random.Random(seed)
    shuffled = names[:]
    rng.shuffle(shuffled)
    val = sorted(shuffled[:n_val])
    test = sorted(shuffled[n_val:n_val + n_test])
    return val, test


def openset_holdout(products: list[str], fraction: float, seed: int) -> tuple[list[str], list[str]]:
    """Return (known, unknown). Unknown products are removed from the gallery."""
    products = sorted(products)
    rng = random.Random(seed)
    k = round(len(products) * fraction)
    unknown = sorted(rng.sample(products, k))
    us = set(unknown)
    return [p for p in products if p not in us], unknown


def sku110k_test_subset(names: list[str], n: int, seed: int) -> list[str]:
    names = sorted(names)
    rng = random.Random(seed)
    return sorted(rng.sample(names, min(n, len(names))))


def write_manifest(split_dir: Path, digests: dict[str, str]) -> None:
    (Path(split_dir) / "MANIFEST.json").write_text(json.dumps(digests, indent=2, sort_keys=True))
