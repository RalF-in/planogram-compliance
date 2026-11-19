"""Build the gallery index, or add/remove a single SKU (F6, A6: indexing a new SKU <= 30 s).

Build (known products only, open-set split):  python scripts/index.py build --method dinov2
Add a SKU:      python scripts/index.py add --image path/to/front.jpg --label Food/Cereals/23
Remove a SKU:   python scripts/index.py remove --label Food/Cereals/23
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data, splits  # noqa: E402
from plano.config import load_config, seed_everything  # noqa: E402
from plano.pipeline import Recogniser  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["build", "add", "remove"])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--method", default=None)
    ap.add_argument("--image"); ap.add_argument("--label")
    ap.add_argument("--all-products", action="store_true", help="index known+unknown (closed-set run)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    rec = Recogniser(cfg, a.method)
    if a.action == "build":
        gal = data.list_gallery(cfg["paths"]["grozi"])
        if not a.all_products:
            known = set(splits.read_split(Path(cfg["paths"]["splits"]) / "gallery_known.txt"))
            gal = {k: v for k, v in gal.items() if k in known}
        rec.build(gal)
    else:
        rec.load()
        if a.action == "add":
            label = a.label or data.label_from_path(Path(a.image).name)
            dt = rec.add_sku(label, a.image)
            print(f"indexed {label} in {dt:.2f} s (A6 target <= 30 s)")
        else:
            rec.remove_sku(a.label); print(f"removed {a.label}")
    rec.save()
    print(f"index saved: {rec.index_dir} ({rec.memory_bytes() / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
