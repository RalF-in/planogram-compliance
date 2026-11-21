"""Merge the Kaggle GPU-run results (A1, A2, A6, kaggle_run) into the local outputs/results.json.
Gallery-dependent Kaggle entries (tune, A3, A4, A5, C7) are NOT merged: they used the pre-fix gallery."""
import json, sys
from pathlib import Path
src = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/kaggle/results_kaggle_v2.json")
K = json.loads(src.read_text()); dst = Path("outputs/results.json"); R = json.loads(dst.read_text())
for k in K:
    if k in ("a1", "a2", "a6", "kaggle_run") or k.startswith("a6_"):
        R[k] = K[k]
dst.write_text(json.dumps(R, indent=2, default=float)); print("merged", sorted(R))
