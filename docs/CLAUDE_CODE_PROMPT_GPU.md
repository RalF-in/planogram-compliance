You are working on my CSE437 Computer Vision course project (Project 5: retail shelf planogram compliance with open-set SKU recognition). Deadline: Thu 26 Nov 2026.

This machine has NO NVIDIA GPU. Run the CPU work here and the GPU work on **Kaggle** using the `kaggle` CLI (free T4 GPU). The brief (C3) allows Colab or Kaggle. Kaggle is used because it can be driven fully from the command line. Work autonomously. Ask me only for logins, manual downloads, or a decision that would change the protocol.

Before you start, read README.md, configs/default.yaml, docs/PROGRESS_LOG.md, docs/CLAUDE_CODE_PROMPT.md and scripts/evaluate.py.

## Part A — local (CPU)
Do steps 0, 1, 2 and the "CPU / MPS only" branch of step 3 in `docs/CLAUDE_CODE_PROMPT.md`, with these changes:
- Do NOT download SKU-110K locally.
- Add the `--skip-sku110k` flag to make_splits.py.
- Add `--gt-only` to the a5 task.
- Add `--max-crops` only if it is needed.
- Commit after each working step.

## Part B — Kaggle (GPU)
1. Run `pip install kaggle` and check that `kaggle datasets list -s sku110k` works. If it fails with an auth error, stop and tell me: "Put kaggle.json in ~/.kaggle/ (Windows: C:\Users\<you>\.kaggle\)". If a kernel push later fails because the account cannot use GPU/internet, tell me to verify my phone number on Kaggle (Settings → Phone verification).
2. **SKU-110K source:** search `kaggle datasets list -s sku110k`. Pick a public dataset that contains `annotations_{train,val,test}.csv` and roughly 11.7k images. Check its file list with `kaggle datasets files`. Write the slug into the README Datasets table as the version used. If none is complete, the kernel must download the original tarball (`http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz`) itself with internet enabled.
3. **Private dataset `<user>/cse437-p5-data`:** upload Grocery_products (Training/ + the GP-180 shelf images under Testing/) and the gist-fixed Planogram_Dataset from local `data/`. Use `kaggle datasets create -p <dir> --dir-mode zip`, and keep it private.
4. **Code:** package the repo (no data/, no .git) together with the committed `splits/` as private dataset `<user>/cse437-p5-code`. Use `kaggle datasets version` for each update.
5. **Config:** create `configs/kaggle.yaml`. Paths should point at `/kaggle/input/...` for data and `/kaggle/working/...` for artifacts, outputs and index. Every other value must be identical to default.yaml.
6. **Kernel script `kaggle/run_gpu.py`:** set `kernel-metadata.json` with `enable_gpu: true`, `enable_internet: true`, `is_private: true` and both datasets plus the SKU-110K dataset as `dataset_sources`. The script should:
   - copy the code to /kaggle/working and pip install the pinned requirements (keep Kaggle's own torch if it is compatible)
   - run `pytest`
   - run `make_splits.py` WITH SKU-110K. Assert that the GP-180 and gallery split hashes equal the ones already committed. If they differ, stop.
   - run `train_detector.py` with a wall-clock guard of ≤ 2 GPU-hours (C3)
   - run `evaluate.py --task` a1, a2, a5 (both variants), a6 `--hardware "Kaggle <GPU name>"`, then a6 again with `CUDA_VISIBLE_DEVICES=''` and `--hardware "Kaggle CPU <cpu name>"`
   - run `error_analysis.py` (with detector), then `make_report.py`
   - merge its results.json with the local CPU results.json; the local file must be copied into the code dataset first
   - write everything to /kaggle/working: `results.json`, `failures/`, `report/`, `splits/` (incl. the SKU-110K split files), `artifacts/detector/best.pt`, `env_lock.txt`
   - checkpoint after training, so that a re-run with `SKIP_TRAIN=1` reuses the weights from a previous kernel output added as an input
7. Push with `kaggle kernels push`, then poll `kaggle kernels status` every ~10 min. If it fails, read the log from `kaggle kernels output`, fix the bug locally (add a test where sensible), and push again. Do not exceed 3 GPU-hours in total across all attempts. Keep a running tally in the log.
8. Download the outputs with `kaggle kernels output`. Copy results.json, failures/, report/, the SKU-110K splits and best.pt into the local repo. Commit the splits, but not best.pt or images.

## Rules (both parts)
- Thresholds and alignment parameters come from gp180_val only.
- Never change config after seeing test numbers.
- Never edit metric code to make a number pass.
- Same seeds everywhere.
- Never commit or publish dataset images publicly: all Kaggle datasets and kernels stay PRIVATE (C14).
- If a criterion misses its target, keep the number and write 2–3 lines on why (gap analysis).

## Part C — hand-off
- Create `handoff_<YYYY-MM-DD>.zip`. It should contain `splits/`, `outputs/` (results.json, failures/, sanity/), `artifacts/thresholds.json`, `report/`, `env_lock.txt` and the gist-fixed GP-180 `annotations/` + `planograms/` (text files only).
- Copy it to `MyDrive/CSE437/` if Google Drive for desktop is installed. Otherwise tell me to upload it.
- Append a dated entry to `docs/PROGRESS_LOG.md`: hardware, Kaggle kernel URL, GPU-hours used, split hashes, every number, and pass/gap per criterion. Add a row to `docs/AI_USAGE_LOG.md`.
- Finish with a table: criterion | result | pass/gap | ran on.
