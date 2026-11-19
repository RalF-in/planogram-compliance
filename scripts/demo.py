"""Demo CLI (C11): shelf image + planogram -> annotated image + JSON/CSV compliance report (F7).

python scripts/demo.py --image data/.../store1_15.jpg --planogram data/Planogram_Dataset/planograms/s1_15.json
python scripts/demo.py --image shelf.jpg --planogram my_edited_planogram.json   # rows-format JSON also accepted
python scripts/demo.py --gradio                                                 # web UI
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data  # noqa: E402
from plano.config import load_config  # noqa: E402
from plano.pipeline import ShelfPipeline, read_bgr  # noqa: E402
from plano.report import annotate, write_report  # noqa: E402


def load_planogram(p: str):
    d = json.loads(Path(p).read_text())
    return data.Planogram.from_json(d) if "rows" in d else data.read_tonioni_planogram(Path(p))


def run(pipe, cfg, image, planogram, out_dir):
    img = read_bgr(image)
    plano = load_planogram(planogram)
    t0 = time.perf_counter()
    boxes, labels, rep = pipe(img, plano)
    dt = time.perf_counter() - t0
    stem = Path(image).stem
    vis = annotate(img, boxes, labels, rep)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{stem}_annotated.jpg"), vis)
    files = write_report(rep, out, stem)
    print(f"{stem}: compliance {rep.compliance:.1f}%  {rep.counts()}  ({dt:.2f} s)  -> {files['json']}")
    return vis, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--image"); ap.add_argument("--planogram")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gradio", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    pipe = ShelfPipeline(cfg)
    out = a.out or cfg["paths"]["outputs"]
    if not a.gradio:
        run(pipe, cfg, a.image, a.planogram, out); return

    import gradio as gr

    def ui(img_file, plano_file):
        vis, rep = run(pipe, cfg, img_file, plano_file, out)
        return vis[..., ::-1], rep.to_dict()

    gr.Interface(ui, [gr.File(label="Shelf image", type="filepath"), gr.File(label="Planogram JSON", type="filepath")],
                 [gr.Image(label="Annotated"), gr.JSON(label="Compliance report")],
                 title="Planogram compliance (CSE437 P5)").launch(share=True)


if __name__ == "__main__":
    main()
