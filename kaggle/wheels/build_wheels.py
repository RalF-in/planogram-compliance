"""CPU-only Kaggle kernel: build wheels for the pinned requirements on Kaggle's Python (3.13), so the GPU
kernel installs them in seconds instead of compiling numpy 1.26.4 / scipy 1.13.1 on GPU time.
Torch/torchvision (Kaggle's CUDA build is kept) and gradio (demo only) are skipped, as in run_gpu.py."""
import subprocess
import sys
from pathlib import Path

W = Path("/kaggle/working")
req = next(Path("/kaggle/input").rglob("requirements.txt"))
lines = [l for l in req.read_text().splitlines()
         if l.strip() and not l.startswith("#") and not l.startswith(("torch==", "torchvision==", "gradio=="))]
(W / "req_kaggle.txt").write_text("\n".join(lines) + "\n")
print(sys.version, lines, flush=True)
subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-w", str(W / "wheels"), "-r",
                str(W / "req_kaggle.txt")], check=True)
print(sorted(p.name for p in (W / "wheels").iterdir()))
