"""Data sanity check (C2): load N GP-180 shelves, check boxes / image paths / gallery labels,
save one annotated image per shelf to outputs/sanity/.

python scripts/sanity_check.py --n 3
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data  # noqa: E402
from plano.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    P = load_config(a.config)["paths"]
    out = Path(P["outputs"]) / "sanity"
    out.mkdir(parents=True, exist_ok=True)
    gallery = data.list_gallery(P["grozi"])
    names = data.list_gp180(P["gp180_ann"])
    print(f"gallery products: {len(gallery)}  GP-180 annotation files: {len(names)}")
    missing_img = [n for n in names
                   if not data.read_gp180_annotation(Path(P["gp180_ann"]) / f"{n}.csv", P["grozi"]).image_path.exists()]
    print(f"annotation files whose shelf image is missing: {missing_img}")
    # provenance check: planogram slots vs annotated boxes on every shelf with both files
    import collections, json
    pairs = sorted(set(names) & {p.stem for p in Path(P["gp180_plano"]).glob("*.json")})
    rows = []
    for n in pairs:
        an = data.read_gp180_annotation(Path(P["gp180_ann"]) / f"{n}.csv", P["grozi"])
        pl = [l for r in data.read_tonioni_planogram(Path(P["gp180_plano"]) / f"{n}.json").rows for l in r]
        ca, cp = collections.Counter(an.labels), collections.Counter(pl)
        rows.append({"shelf": n, "boxes": len(an.labels), "slots": len(pl), "same_multiset": ca == cp,
                     "only_in_annotation": sum((ca - cp).values()), "only_in_planogram": sum((cp - ca).values())})
    diff = [r for r in rows if not r["same_multiset"]]
    summary = {"pairs": len(pairs), "identical_label_multiset": len(pairs) - len(diff), "differing": diff}
    (out / "gp180_consistency.json").write_text(json.dumps({"summary": summary, "shelves": rows}, indent=1))
    print(f"planogram vs annotation: {summary['identical_label_multiset']}/{len(pairs)} identical; differing: "
          f"{[(r['shelf'], r['boxes'], r['slots']) for r in diff]}")
    step = max(1, len(names) // a.n)
    for n in names[::step][: a.n]:
        ann = data.read_gp180_annotation(Path(P["gp180_ann"]) / f"{n}.csv", P["grozi"])
        plano = data.read_tonioni_planogram(Path(P["gp180_plano"]) / f"{n}.json")
        img = cv2.imread(str(ann.image_path))
        h, w = img.shape[:2]
        not_in_gallery = sorted({l for l in ann.labels if l not in gallery})
        plano_labels = {l for r in plano.rows for l in r}
        print(f"{n}: image {w}x{h}, {len(ann.boxes)} boxes, {len(set(ann.labels))} SKUs, "
              f"planogram {len(plano.rows)} rows / {sum(map(len, plano.rows))} slots, "
              f"labels not in gallery: {not_in_gallery}, plano labels not in gallery: "
              f"{sorted(plano_labels - set(gallery))}")
        for (x1, y1, x2, y2), lab in zip(ann.boxes.astype(int), ann.labels):
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 6)
            cv2.putText(img, lab.split("/")[-2] + "/" + lab.split("/")[-1], (max(x1, 0) + 10, max(y1, 0) + 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 255), 5)
        cv2.imwrite(str(out / f"{n}.jpg"), cv2.resize(img, (w // 3, h // 3)))


if __name__ == "__main__":
    main()
