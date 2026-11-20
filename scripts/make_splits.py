"""Create and hash every split list BEFORE any tuning (C4). Commit splits/ to git afterwards.

python scripts/make_splits.py --config configs/default.yaml
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data, splits  # noqa: E402
from plano.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--skip-sku110k", action="store_true",
                    help="write only GP-180 + gallery splits (no SKU-110K annotations on this machine)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    P, S, seed = cfg["paths"], cfg["splits"], cfg["seed"]
    out = Path(P["splits"])
    dig = {}

    # SKU-110K: official train/val/test; test subset of >= 500 images for A1
    sku = Path(P["sku110k"]) / "annotations"
    for part in () if a.skip_sku110k else ("train", "val", "test"):
        names = sorted(data.read_sku110k_csv(sku / f"annotations_{part}.csv"))
        if part == "train":
            names = splits.sku110k_test_subset(names, cfg["detector"]["train_subset"], seed)
        if part == "test":
            names = splits.sku110k_test_subset(names, S["sku110k_test_subset"], seed)
        dig[f"sku110k_{part}.txt"] = splits.write_split(out / f"sku110k_{part}.txt", names)

    # GP-180: 20 val / 50 test (only shelves that have both annotation and planogram)
    ann = set(data.list_gp180(P["gp180_ann"]))
    pla = {p.stem for p in Path(P["gp180_plano"]).glob("*.json")}
    both = sorted(ann & pla)
    print(f"GP-180 shelves with annotation+planogram: {len(both)}")
    val, test = splits.gp180_val_test(both, S["gp180_val"], S["gp180_test"], seed)
    dig["gp180_val.txt"] = splits.write_split(out / "gp180_val.txt", val)
    dig["gp180_test.txt"] = splits.write_split(out / "gp180_test.txt", test)

    # Open-set: 20% of gallery products held out (unknown)
    gallery = sorted(data.list_gallery(P["grozi"]))
    known, unknown = splits.openset_holdout(gallery, S["openset_fraction"], seed)
    dig["gallery_known.txt"] = splits.write_split(out / "gallery_known.txt", known)
    dig["gallery_unknown.txt"] = splits.write_split(out / "gallery_unknown.txt", unknown)
    print(f"gallery: {len(gallery)} products, known {len(known)}, unknown {len(unknown)}")

    splits.write_manifest(out, dig)
    for k, v in dig.items():
        print(f"{v}  {k}")


if __name__ == "__main__":
    main()
