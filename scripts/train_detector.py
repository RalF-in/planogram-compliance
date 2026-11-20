"""F1: fine-tune a class-agnostic YOLOv8 on SKU-110K (budget <= 2 GPU-hours, C3).

python scripts/train_detector.py --config configs/default.yaml
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from plano import data, splits  # noqa: E402
from plano.config import load_config, seed_everything  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-hours", type=float, default=2.0,
                    help="C3 wall-clock guard: stop before an epoch that would end past this budget")
    a = ap.parse_args()
    cfg = load_config(a.config)
    seed_everything(cfg["seed"])
    P, D = cfg["paths"], cfg["detector"]
    root = Path(P["sku110k"])
    yolo = Path("data/sku110k_yolo")
    # Ultralytics finds labels by swapping 'images'->'labels' in the path, so mirror the layout
    for part in ("train", "val"):
        names = splits.read_split(Path(P["splits"]) / f"sku110k_{part}.txt")
        img_out = yolo / part / "images"; img_out.mkdir(parents=True, exist_ok=True)
        for n in names:
            dst = img_out / n
            if not dst.exists():
                dst.symlink_to((root / "images" / n).resolve())
        data.sku110k_to_yolo(root / "annotations" / f"annotations_{part}.csv", img_out, yolo / part, names)
    yaml_path = yolo / "sku110k.yaml"
    yaml_path.write_text(f"path: {yolo.resolve()}\ntrain: train/images\nval: val/images\nnames: {{0: object}}\n")

    from ultralytics import YOLO, settings

    # third-party logger/tuner callbacks are irrelevant here and break with newer preinstalled packages
    # (Kaggle: ray's raytune callback -> AttributeError at the first epoch end); switch them all off
    settings.update({k: False for k in ("raytune", "wandb", "mlflow", "comet", "clearml", "dvc", "neptune",
                                        "tensorboard", "hub") if k in settings})

    t0 = time.time()
    model = YOLO(D["model"])

    def guard(trainer):  # stop if one more epoch (at the mean epoch time so far) would exceed the budget
        done = trainer.epoch + 1
        per_epoch = (time.time() - t0) / done
        if (time.time() - t0) + per_epoch > a.max_hours * 3600:
            print(f"[guard] stopping after epoch {done}: next epoch would exceed {a.max_hours} h")
            trainer.stop = True

    model.add_callback("on_fit_epoch_end", guard)
    model.train(data=str(yaml_path), imgsz=D["imgsz"], epochs=D["epochs"], batch=D["batch"],
                seed=cfg["seed"], deterministic=True, max_det=D["max_det"], project="runs", name="sku110k",
                exist_ok=True, plots=True)
    hours = (time.time() - t0) / 3600
    best = Path("runs/sku110k/weights/best.pt")
    Path(P["detector_weights"]).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, P["detector_weights"])
    print(f"training wall-clock: {hours:.2f} GPU-hours (budget 2.0) -> {P['detector_weights']}")
    Path("artifacts/detector/train_time.txt").write_text(f"{hours:.3f}\n")


if __name__ == "__main__":
    main()
