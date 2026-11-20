"""Dataset readers: GP-180 annotations, Tonioni planograms, Grocery Products gallery, SKU-110K.

Formats (verified against reference code github.com/laitalaj/cvpce, MIT):
  * GP-180 annotation  sX_Y.csv : rows  "Food/<cat>/.../<id>.jpg, x1, y1, x2, y2"
    shelf image path              : Testing/store{X}/images/store{X}_{Y}.jpg
  * Planogram          sX_Y.json: {"objects":[{"img_path","width","height"},..],
                                    "graph":[{"ogg":obj_idx,"n":i,"s":i,"e":i,"w":i},..]} (-1 = none)
  * SKU-110K csv (no header): image_name,x1,y1,x2,y2,class,image_width,image_height
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ANN_RE = re.compile(r"^s(\d+)_(\d+)\.csv$")


def label_from_path(p: str) -> str:
    """'Food/Cereals/23.jpg' -> 'Food/Cereals/23' (canonical SKU id)."""
    p = p.strip().replace("\\", "/")
    if p.startswith("Training/"):
        p = p[len("Training/"):]
    return p.rsplit(".", 1)[0]


@dataclass
class ShelfAnnotation:
    name: str                 # 's1_15'
    image_path: Path
    boxes: np.ndarray         # (N,4) x1,y1,x2,y2
    labels: list[str] = field(default_factory=list)


def read_gp180_annotation(csv_path: Path, grozi_root: Path) -> ShelfAnnotation:
    csv_path = Path(csv_path)
    m = ANN_RE.match(csv_path.name)
    if not m:
        raise ValueError(f"not a GP-180 annotation file: {csv_path}")
    store, img = m.group(1), m.group(2)
    boxes, labels = [], []
    with open(csv_path) as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 5:
                continue
            labels.append(label_from_path(row[0]))
            boxes.append([float(v) for v in row[1:]])
    img_dir = Path(grozi_root) / "Testing" / f"store{store}" / "images"
    image_path = img_dir / f"store{store}_{img}.jpg"
    if not image_path.exists() and (img_dir / f"{img}.jpg").exists():
        image_path = img_dir / f"{img}.jpg"  # Drive copy of Grocery Products names shelves '<Y>.jpg'
    return ShelfAnnotation(
        name=csv_path.stem,
        image_path=image_path,
        boxes=np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        labels=labels,
    )


def list_gp180(ann_dir: Path) -> list[str]:
    return sorted(p.stem for p in Path(ann_dir).glob("s*_*.csv") if ANN_RE.match(p.name))


# ---------------------------------------------------------------- planograms
@dataclass
class Planogram:
    """Planogram as an ordered list of rows (top->bottom), each a left->right list of SKU ids."""
    name: str
    rows: list[list[str]]

    def to_json(self) -> dict:
        return {"name": self.name, "rows": self.rows}

    @staticmethod
    def from_json(d: dict) -> "Planogram":
        return Planogram(d["name"], [list(r) for r in d["rows"]])

    @property
    def n_slots(self) -> int:
        return sum(len(r) for r in self.rows)


def read_tonioni_planogram(json_path: Path) -> Planogram:
    """Convert a Tonioni graph planogram into rows of SKU labels.

    Rows start at nodes with w == -1 and follow 'e' links. Row order is derived from the
    vertical links: level(node) = 0 if it has no 'n' neighbour else level(n)+1, row level =
    min over its nodes. Orientation (which of n/s is 'up') is validated on the val split; the
    shelf aligner is order-agnostic between rows (Hungarian row matching) so a flip is harmless.
    """
    d = json.loads(Path(json_path).read_text())
    graph, objects = d["graph"], d["objects"]
    lab = lambda i: label_from_path(objects[graph[i]["ogg"]]["img_path"])  # noqa: E731

    level: dict[int, int] = {}

    def lvl(i: int, seen=()) -> int:
        if i in level:
            return level[i]
        n = graph[i].get("n", -1)
        level[i] = 0 if n < 0 or n in seen else lvl(n, seen + (i,)) + 1
        return level[i]

    rows = []
    for start, entry in enumerate(graph):
        if entry.get("w", -1) != -1:
            continue
        row, cur, seen = [], start, set()
        while cur >= 0 and cur not in seen:
            seen.add(cur)
            row.append(cur)
            cur = graph[cur].get("e", -1)
        rows.append(row)
    rows.sort(key=lambda r: min(lvl(i) for i in r))
    return Planogram(Path(json_path).stem, [[lab(i) for i in r] for r in rows])


def planogram_from_annotation(ann: ShelfAnnotation, row_eps_frac: float = 0.5) -> Planogram:
    """Ground-truth 'as-is' planogram from GT boxes (used for tests and sanity checks)."""
    from .shelf import group_rows

    rows = group_rows(ann.boxes, row_eps_frac)
    return Planogram(ann.name, [[ann.labels[i] for i in r] for r in rows])


# ---------------------------------------------------------------- gallery
def list_gallery(grozi_root: Path) -> dict[str, Path]:
    """All studio reference images: {sku_id: path}. One image per product (C: single reference)."""
    root = Path(grozi_root) / "Training"
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if rel.parts and rel.parts[0] == "Background":
            continue  # 71 shelf / price-tag photos, not product studio images (dataset README)
        if any(part.lower() in ("original", "originals") for part in rel.parts[:-1]):
            continue  # duplicate high-res copies of existing products in some copies (not in TrainingFiles.txt)
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            out[label_from_path(str(p.relative_to(root)))] = p
    return out


# ---------------------------------------------------------------- SKU-110K
def read_sku110k_csv(csv_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with open(csv_path) as f:
        for row in csv.reader(f):
            if len(row) < 8:
                continue
            name = row[0]
            e = out.setdefault(name, {"boxes": [], "w": int(row[6]), "h": int(row[7])})
            e["boxes"].append([float(v) for v in row[1:5]])
    for e in out.values():
        e["boxes"] = np.asarray(e["boxes"], dtype=np.float32)
    return out


def sku110k_to_yolo(csv_path: Path, img_dir: Path, out_dir: Path, names: list[str]) -> Path:
    """Write YOLO-format labels (single class 0) and an image list for Ultralytics."""
    ann = read_sku110k_csv(csv_path)
    lbl_dir = Path(out_dir) / "labels"
    lbl_dir.mkdir(parents=True, exist_ok=True)
    img_list = []
    for n in names:
        if n not in ann:
            continue
        e = ann[n]
        w, h = e["w"], e["h"]
        b = e["boxes"]
        cx, cy = (b[:, 0] + b[:, 2]) / 2 / w, (b[:, 1] + b[:, 3]) / 2 / h
        bw, bh = (b[:, 2] - b[:, 0]) / w, (b[:, 3] - b[:, 1]) / h
        lines = [f"0 {a:.6f} {c:.6f} {d:.6f} {g:.6f}" for a, c, d, g in zip(cx, cy, bw, bh)]
        (lbl_dir / (Path(n).stem + ".txt")).write_text("\n".join(lines))
        img_list.append(str((Path(img_dir) / n).resolve()))
    lst = Path(out_dir) / "images.txt"
    lst.write_text("\n".join(img_list))
    return lst
