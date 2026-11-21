"""Tests for real-data format handling (added 2026-11-20 when GP-180 was first loaded)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from plano.data import list_gallery, read_gp180_annotation, read_tonioni_planogram  # noqa: E402
from prepare_gp180 import convert_csv_line, convert_plano  # noqa: E402


def test_convert_raw_tonioni_formats(tmp_path):
    row = convert_csv_line("X:/Grocery stores/Grocery_products/Training//Food/Rice/17.jpg,"
                           "[-115, -68],[259, -68],[259, 537],[-115, 537],")
    assert row == ["Food/Rice/17.jpg", -115, -68, 259, 537]
    raw = {"oggetti": [{"width": 1, "height": 2, "name": "pippo",
                        "img_path": "X:/a/Training//Food/Tea/1.jpg"}],
           "grafo": [{"ogg": 0, "n": -1, "s": -1, "e": -1, "w": -1}]}
    f = tmp_path / "s1_1.json"
    f.write_text(json.dumps(convert_plano(raw)))
    assert read_tonioni_planogram(f).rows == [["Food/Tea/1"]]


def test_shelf_image_name_fallback_and_gallery_excludes_background(tmp_path):
    img_dir = tmp_path / "Testing" / "store1" / "images"
    img_dir.mkdir(parents=True)
    (img_dir / "14.jpg").write_bytes(b"x")
    ann = tmp_path / "s1_14.csv"
    ann.write_text("Food/Rice/17.jpg,1,2,3,4\n")
    a = read_gp180_annotation(ann, tmp_path)
    assert a.image_path == img_dir / "14.jpg" and a.labels == ["Food/Rice/17"]
    for p in ("Training/Food/Rice/17.jpg", "Training/Background/1.jpg", "Training/Food/Rice/originals/17.jpg",
              "Training/Food/Tea/Original/3.JPG"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"x")
    assert list(list_gallery(tmp_path)) == ["Food/Rice/17"]


def test_a5_gt_only_skips_detector(monkeypatch):
    import evaluate
    calls = []
    monkeypatch.setattr(evaluate, "a5", lambda ctx, m, use_det, oracle=False:
                        calls.append((use_det, oracle)) or {"det": use_det, "oracle": oracle})
    out = evaluate.a5_variants(None, "dinov2", gt_only=True)
    assert set(out) == {"gt_boxes", "gt_oracle"} and all(not use for use, _ in calls)
    calls.clear()
    assert set(evaluate.a5_variants(None, "dinov2")) == {"gt_boxes", "gt_oracle", "detector"}
    assert (True, False) in calls


def test_kaggle_config_differs_only_in_paths():
    from plano.config import load_config
    root = Path(__file__).resolve().parents[1] / "configs"
    d, k = load_config(root / "default.yaml"), load_config(root / "kaggle.yaml")
    assert set(d["paths"]) == set(k["paths"])
    d.pop("paths"); k.pop("paths")
    assert d == k


def test_crop_subset_is_seeded_and_shared():
    import evaluate
    a = evaluate.crop_subset(656, 60, 437)
    assert a == evaluate.crop_subset(656, 60, 437) and len(set(a)) == 60 and a == sorted(a)
    assert evaluate.crop_subset(10, None, 437) == list(range(10))
