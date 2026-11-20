"""Build data/Planogram_Dataset/ (GP-180 2017 annotations + planograms) from the Tonioni files
that ship inside the Grocery Products Drive archive (folders bb/ and planos/), then apply the
laitalaj gist fixes (C2).

Why: the official zip (vision.deis.unibo.it/.../PlanogramDataset.zip) was unreachable on
2026-11-20 (no Wayback copy). The Drive archive carries the same Tonioni annotations in the raw
format: bb/sX_Y.csv rows are "<abs path>.jpg,[x,y],[x,y],[x,y],[x,y]," (4 box corners) and
planos/sX_Y.json uses Italian keys {"oggetti","grafo"}. This script is a pure format translation
to the layout read by plano.data (and by github.com/laitalaj/cvpce):
  annotations/sX_Y.csv : "Food/<cat>/<id>.jpg, x1, y1, x2, y2"   (min/max of the 4 corners)
  planograms/sX_Y.json : {"objects":[{"img_path","width","height"}], "graph":[...]}
No box, label or graph link is changed except by the two gist files (s2_9.json, s4_46.json).

python scripts/prepare_gp180.py --raw data/_tonioni_raw --out data/Planogram_Dataset
"""
import argparse
import csv
import json
import re
import urllib.request
from pathlib import Path

_G = "https://gist.githubusercontent.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2/raw/"
GIST_FILES = {  # pinned revisions of gist 09778eab24c0d16b8447d6ca3360c7b2
    "s2_9.json": _G + "4ddbeb4fb9c2a7fdafba1aa895491669a870554a/s2_9.json",
    "s4_46.json": _G + "641d9d6a5c178483f310e07c367ae2f1b511b345/s4_46.json",
}
PT_RE = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")


def rel_training(p: str) -> str:
    """'X:/Grocery stores/Grocery_products/Training//Food/Rice/17.jpg' -> 'Food/Rice/17.jpg'."""
    p = p.strip().replace("\\", "/")
    if "/Training/" in p:
        p = p.split("/Training/", 1)[1]
    return p.lstrip("/")


def convert_csv_line(line: str):
    line = line.strip()
    if not line:
        return None
    path = line.split(",", 1)[0]
    pts = [(float(x), float(y)) for x, y in PT_RE.findall(line)]
    if len(pts) != 4:
        raise ValueError(f"expected 4 corners: {line!r}")
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return [rel_training(path), round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))]


def convert_plano(d: dict) -> dict:
    objs = d["oggetti"] if "oggetti" in d else d["objects"]
    graph = d["grafo"] if "grafo" in d else d["graph"]
    return {
        "objects": [{"img_path": rel_training(o["img_path"]), "width": o["width"], "height": o["height"]}
                    for o in objs],
        "graph": graph,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/_tonioni_raw")
    ap.add_argument("--out", default="data/Planogram_Dataset")
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    (out / "annotations").mkdir(parents=True, exist_ok=True)
    (out / "planograms").mkdir(parents=True, exist_ok=True)

    n_box = 0
    for f in sorted((raw / "bb").glob("s*_*.csv")):
        rows = [r for r in map(convert_csv_line, f.read_text().splitlines()) if r]
        n_box += len(rows)
        with open(out / "annotations" / f.name, "w", newline="") as g:
            csv.writer(g).writerows(rows)
    for f in sorted((raw / "planos").glob("s*_*.json")):
        (out / "planograms" / f.name).write_text(json.dumps(convert_plano(json.loads(f.read_text())), indent=1))

    # gist fixes (laitalaj): replace the two inconsistent planograms verbatim
    changed = []
    for name, url in GIST_FILES.items():
        body = urllib.request.urlopen(url, timeout=60).read()
        json.loads(body)  # must parse
        (out / "planograms" / name).write_bytes(body)
        changed.append(name)
    print(f"annotations: {len(list((out / 'annotations').glob('*.csv')))} files, {n_box} boxes")
    print(f"planograms: {len(list((out / 'planograms').glob('*.json')))} files; gist-fixed: {changed}")


if __name__ == "__main__":
    main()
