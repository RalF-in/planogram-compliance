"""Kaggle GPU kernel (T4): everything that needs a GPU or SKU-110K (A1, A2, A5-detector, A6, F1 training).

Pushed with `kaggle kernels push -p kaggle/` (see kaggle/README.md). Inputs (all PRIVATE, C14):
  <user>/cse437-p5-code   repo snapshot (git archive) + local/ (CPU results.json, thresholds.json)
  <user>/cse437-p5-data   Grocery_products/ + Planogram_Dataset/ (gist-fixed)
  public SKU-110K         SKU110K_fixed/{images,annotations}
Env: SKIP_TRAIN=1 reuses best.pt found under /kaggle/input (a previous kernel output added as input).
Every step is logged to /kaggle/working/run_log.txt; per-step status -> run_status.json. A failing
evaluation step does not abort later ones, so a single run yields as many numbers as possible.
"""
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

W = Path("/kaggle/working")
IN = Path("/kaggle/input")
LOG = W / "run_log.txt"
STATUS: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
T0 = time.time()
TRAIN_MAX_HOURS = float(os.environ.get("TRAIN_MAX_HOURS", "1.6"))   # C3 <= 2; keeps the kernel < 3 GPU-h
SKIP_TRAIN = os.environ.get("SKIP_TRAIN", "0") == "1"


def log(msg):
    line = f"[{(time.time() - T0) / 60:6.1f} min] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def save_status():
    STATUS["elapsed_h"] = round((time.time() - T0) / 3600, 3)
    (W / "run_status.json").write_text(json.dumps(STATUS, indent=2))


def sh(name, cmd, cwd=W, env=None, fatal=False):
    log(f"$ {cmd}")
    t = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, env={**os.environ, **(env or {})},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(LOG, "a") as f:
        f.write(p.stdout)
    print(p.stdout[-4000:], flush=True)
    ok = p.returncode == 0
    STATUS["steps"][name] = {"ok": ok, "minutes": round((time.time() - t) / 60, 2), "rc": p.returncode}
    save_status()
    log(f"{'OK ' if ok else 'FAIL'} {name} ({(time.time() - t) / 60:.1f} min)")
    if fatal and not ok:
        raise SystemExit(f"fatal step failed: {name}")
    return ok


def find_one(pattern):
    hits = sorted(IN.rglob(pattern))
    if not hits:
        raise FileNotFoundError(f"{pattern} not found under {IN}")
    return hits[0]


def main():
    W.mkdir(exist_ok=True)
    log(f"python {sys.version.split()[0]}  inputs: {sorted(p.name for p in IN.iterdir())}")

    # ---- locate inputs (mount names can differ between Kaggle versions)
    code_src = find_one("scripts/evaluate.py").parents[1]
    sku = find_one("annotations_train.csv").parents[1]
    gp_ann = find_one("Planogram_Dataset/annotations/s1_14.csv").parent
    grozi = find_one("Grocery_products/Testing").parent
    code = W / "code"
    if code.exists():
        shutil.rmtree(code)
    shutil.copytree(code_src, code)
    log(f"code={code_src} sku110k={sku} gp_ann={gp_ann} grozi={grozi}")

    # ---- config: kaggle.yaml, with input paths re-resolved if the mount differs (paths only)
    import yaml
    cfg = yaml.safe_load((code / "configs/kaggle.yaml").read_text())
    cfg["paths"].update(sku110k=str(sku), grozi=str(grozi), gp180_ann=str(gp_ann),
                        gp180_plano=str(gp_ann.parent / "planograms"))
    conf = code / "configs/kaggle_resolved.yaml"
    conf.write_text(yaml.safe_dump(cfg, sort_keys=False))
    C = f"--config {conf}"
    n_img = sum(1 for _ in (sku / "images").glob("*.jpg"))
    STATUS["sku110k_images"] = n_img
    log(f"SKU-110K images: {n_img}")
    assert n_img >= 11700, "incomplete SKU-110K copy"

    # ---- environment: pinned requirements, but keep Kaggle's CUDA torch/torchvision (and skip gradio,
    #      only used by the demo) so the preinstalled CUDA stack is not replaced
    req = [l for l in (code / "requirements.txt").read_text().splitlines()
           if l.strip() and not l.startswith("#") and not l.startswith(("torch==", "torchvision==", "gradio=="))]
    (W / "req_kaggle.txt").write_text("\n".join(req) + "\n")
    # prebuilt wheels from the CPU-only kernel <user>/cse437-p5-wheels (no compiling on GPU time)
    whl = sorted(IN.rglob("numpy-1.26.4-*.whl"))
    find_links = f"--find-links {whl[0].parent}" if whl else ""
    log(f"prebuilt wheels: {whl[0].parent if whl else 'none (will compile)'}")
    sh("pip", f"pip install -q {find_links} -r {W/'req_kaggle.txt'}", fatal=True)
    # numpy is pinned to 1.26.4 (requirements.txt); preinstalled packages built against numpy 2 must still
    # import - if not, install numpy-1.x-compatible builds of them and check again (cheap, before any GPU work)
    smoke = ('python -c "import numpy, scipy, cv2, torch, torchvision, ultralytics, open_clip, pandas, '
             'matplotlib, yaml; print(numpy.__version__, torch.__version__, ultralytics.__version__)"')
    if not sh("import_check", smoke):
        sh("pip_compat", 'pip install -q "pandas==2.2.3" "matplotlib==3.9.2" "scikit-learn==1.5.2" numpy==1.26.4')
        sh("import_check_2", smoke, fatal=True)
    import torch  # noqa: E402  (after pip)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    cpu = platform.processor() or "unknown"
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    STATUS.update(gpu=gpu, cpu=cpu, torch=torch.__version__)
    log(f"torch {torch.__version__} gpu={gpu} cpu={cpu}")
    sh("env_lock", f"pip freeze > {W/'env_lock.txt'}")
    sh("pytest", "python -m pytest -q tests", cwd=code, fatal=True)

    # ---- splits WITH SKU-110K; GP-180 + gallery hashes must equal the committed ones (C4)
    committed = json.loads((code / "splits/MANIFEST.json").read_text())
    sh("make_splits", f"python {code}/scripts/make_splits.py {C}", fatal=True)
    new = json.loads((W / "splits/MANIFEST.json").read_text())
    diff = {k: (v, new.get(k)) for k, v in committed.items() if new.get(k) != v}
    STATUS["split_hashes"] = new
    STATUS["split_hash_mismatch"] = diff
    save_status()
    if diff:
        raise SystemExit(f"split hashes differ from committed ones: {diff}")
    log("split hashes match the committed GP-180/gallery splits")

    # ---- local CPU results + val-tuned thresholds (never re-tuned here)
    (W / "outputs").mkdir(exist_ok=True)
    (W / "artifacts").mkdir(exist_ok=True)
    local = code / "local"
    shutil.copy(local / "thresholds.json", W / "artifacts/thresholds.json")
    local_R = json.loads((local / "results.json").read_text())
    (W / "outputs/results.json").write_text(json.dumps(local_R, indent=2))

    # ---- F1 training (C3 wall-clock guard) or reuse previous weights
    best = W / "artifacts/detector/best.pt"
    if SKIP_TRAIN:
        prev = find_one("best.pt")
        best.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(prev, best)
        log(f"SKIP_TRAIN: reusing {prev}")
    else:
        sh("train_detector", f"python {code}/scripts/train_detector.py {C} --max-hours {TRAIN_MAX_HOURS}",
           fatal=True)
    STATUS["train_hours"] = (W / "artifacts/detector/train_time.txt").read_text().strip() \
        if (W / "artifacts/detector/train_time.txt").exists() else None
    save_status()

    # ---- GPU evaluations
    ev = f"python {code}/scripts/evaluate.py {C}"
    sh("a1", f"{ev} --task a1")
    sh("a2", f"{ev} --task a2")
    sh("a5", f"{ev} --task a5")
    sh("error_analysis", f"python {code}/scripts/error_analysis.py {C}")
    # CPU first, so results["a6"] (read by make_report) ends up as the GPU run; both stay under a6_<hardware>
    sh("a6_cpu", f'{ev} --task a6 --hardware "Kaggle CPU {cpu}"', env={"CUDA_VISIBLE_DEVICES": ""})
    sh("a6_gpu", f'{ev} --task a6 --hardware "Kaggle {gpu}"')

    # ---- merge: Kaggle numbers on top of the local CPU file; keep the local A5-GT run for reference
    R = json.loads((W / "outputs/results.json").read_text())
    for k, v in local_R.items():
        R.setdefault(k, v)
    if "a5" in local_R and "gt_boxes" in local_R["a5"]:
        R.setdefault("a5", {})["gt_boxes_local"] = local_R["a5"]["gt_boxes"]
    R["kaggle_run"] = {"gpu": gpu, "cpu": cpu, "torch": torch.__version__, "train_hours": STATUS["train_hours"],
                       "sku110k_images": n_img, "kernel_hours": round((time.time() - T0) / 3600, 3)}
    (W / "outputs/results.json").write_text(json.dumps(R, indent=2, default=float))
    sh("make_report", f"python {code}/scripts/make_report.py {C}")

    # ---- collect outputs; drop large intermediates (indices, YOLO symlink tree, last.pt)
    shutil.copy(W / "outputs/results.json", W / "results.json")
    for d in ("failures",):
        if (W / "outputs" / d).exists():
            shutil.copytree(W / "outputs" / d, W / d, dirs_exist_ok=True)
    shutil.copytree(code / "report", W / "report", dirs_exist_ok=True)
    for junk in (W / "artifacts/eval_index", W / "artifacts/index", W / "data", W / "code"):
        shutil.rmtree(junk, ignore_errors=True)
    for p in W.glob("runs/**/last.pt"):
        p.unlink()
    STATUS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_status()
    log("done")


if __name__ == "__main__":
    try:
        main()
    finally:
        save_status()
