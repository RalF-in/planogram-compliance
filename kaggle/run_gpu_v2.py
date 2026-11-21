"""Kaggle GPU kernel, v2 gap-fix round (docs/CLAUDE_CODE_PROMPT_FIXES.md, E1). No training.

Inputs (PRIVATE, C14): <user>/cse437-p5-code (repo + local/{results.json,thresholds.json,best.pt}),
<user>/cse437-p5-data, public SKU-110K, prebuilt wheels kernel. Steps:
  E1.2  A1 tiling chosen on a seeded 300-image SKU-110K VAL subset at conf_eval (scripts/select_v2.py det-sku)
  E1.4  test, once: a1 (chosen tiling), a2 + a6 GPU with the val-chosen v2 pipeline (configs/default.yaml)
Pipeline settings (detector conf/tiling, method, open-set rule) were chosen on gp180_val on the Mac and are
already in the committed config / thresholds.json. Log: run_log.txt, status: run_status.json.
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

W, IN = Path("/kaggle/working"), Path("/kaggle/input")
LOG = W / "run_log.txt"
STATUS: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
T0 = time.time()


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
    code_src = find_one("scripts/select_v2.py").parents[1]
    sku = find_one("annotations_train.csv").parents[1]
    gp_ann = find_one("Planogram_Dataset/annotations/s1_14.csv").parent
    grozi = find_one("Grocery_products/Testing").parent
    code = W / "code"
    shutil.rmtree(code, ignore_errors=True)
    shutil.copytree(code_src, code)
    log(f"python {sys.version.split()[0]} code={code_src} sku110k={sku} grozi={grozi}")

    import yaml
    cfg = yaml.safe_load((code / "configs/kaggle.yaml").read_text())
    cfg["paths"].update(sku110k=str(sku), grozi=str(grozi), gp180_ann=str(gp_ann),
                        gp180_plano=str(gp_ann.parent / "planograms"))
    conf = code / "configs/kaggle_resolved.yaml"
    conf.write_text(yaml.safe_dump(cfg, sort_keys=False))
    C = f"--config {conf}"

    req = [l for l in (code / "requirements.txt").read_text().splitlines()
           if l.strip() and not l.startswith("#") and not l.startswith(("torch==", "torchvision==", "gradio=="))]
    (W / "req_kaggle.txt").write_text("\n".join(req) + "\n")
    whl = sorted(IN.rglob("numpy-1.26.4-*.whl"))
    sh("pip", f"pip install -q {'--find-links ' + str(whl[0].parent) if whl else ''} -r {W/'req_kaggle.txt'}", fatal=True)
    smoke = ('python -c "import numpy, scipy, cv2, torch, torchvision, ultralytics, open_clip, pandas, '
             'matplotlib, yaml; print(numpy.__version__, torch.__version__, ultralytics.__version__)"')
    if not sh("import_check", smoke):
        sh("pip_compat", 'pip install -q "pandas==2.2.3" "matplotlib==3.9.2" "scikit-learn==1.5.2" numpy==1.26.4')
        sh("import_check_2", smoke, fatal=True)
    import torch  # noqa: E402
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    STATUS.update(gpu=gpu, torch=torch.__version__)
    sh("pytest", "python -m pytest -q tests", cwd=code, fatal=True)

    # splits: regenerate WITH SKU-110K; every hash must equal the committed MANIFEST (C4)
    committed = json.loads((code / "splits/MANIFEST.json").read_text())
    sh("make_splits", f"python {code}/scripts/make_splits.py {C}", fatal=True)
    new = json.loads((W / "splits/MANIFEST.json").read_text())
    diff = {k: (v, new.get(k)) for k, v in committed.items() if new.get(k) != v}
    STATUS["split_hash_mismatch"] = diff; save_status()
    if diff:
        raise SystemExit(f"split hashes differ from committed ones: {diff}")

    local = code / "local"
    for d in ("outputs", "artifacts/detector"):
        (W / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(local / "thresholds.json", W / "artifacts/thresholds.json")
    shutil.copy(local / "best.pt", W / "artifacts/detector/best.pt")
    (W / "outputs/results.json").write_text("{}")

    # E1.2: A1 tiling on SKU-110K val (seeded 300 images), then write it into the resolved config
    ok = sh("select_det_sku", f"python {code}/scripts/select_v2.py det-sku {C}")
    if ok:
        sel = json.loads((W / "outputs/select/det_sku.json").read_text())
        cfg["detector"]["eval"]["tiling"] = sel["tiling"]
        conf.write_text(yaml.safe_dump(cfg, sort_keys=False))
        log(f"A1 tiling chosen on val: {sel['chosen']}  AP50 {sel['AP50']}")

    ev = f"python {code}/scripts/evaluate.py {C}"
    sh("a1", f"{ev} --task a1")
    sh("a2", f"{ev} --task a2")
    sh("a6_gpu", f'{ev} --task a6 --hardware "Kaggle {gpu}"')

    R = json.loads((W / "outputs/results.json").read_text())
    R["kaggle_run_v2"] = {"gpu": gpu, "torch": torch.__version__, "kernel_hours": round((time.time() - T0) / 3600, 3)}
    (W / "outputs/results.json").write_text(json.dumps(R, indent=2, default=float))
    shutil.copy(W / "outputs/results.json", W / "results_v2.json")
    shutil.copytree(W / "outputs/select", W / "select", dirs_exist_ok=True)
    for junk in (W / "artifacts", W / "data", W / "code", W / "splits"):
        shutil.rmtree(junk, ignore_errors=True)
    STATUS["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    log("done")


if __name__ == "__main__":
    try:
        main()
    finally:
        save_status()
