You are working on my CSE437 Computer Vision course project (Project 5: retail shelf planogram compliance with open-set SKU recognition). Deadline: Thu 26 Nov 2026. The code already exists and passes 12 unit tests. Nothing has been run on real data yet. Your job is to get the data and produce real results on THIS machine, without breaking the experimental protocol.

## 0. Setup
- The repo is in the current folder (`planogram-compliance/`, unzipped from planogram-compliance.zip). Read `README.md`, `configs/default.yaml`, `docs/PROGRESS_LOG.md` and `scripts/evaluate.py` first.
- Create a venv (Python 3.10–3.11) and run `pip install -r requirements.txt`. If a pinned version has no wheel for this OS, use the nearest version and note it. Then run `pip freeze > env_lock.txt`.
- Run `python -m pytest -q tests`. All 12 must pass before you continue.
- Detect the hardware: an NVIDIA GPU (`torch.cuda.is_available()`), Apple MPS, or CPU only. Record the CPU/GPU model and RAM. Every later step depends on this.

## 1. Data (C2). Record each download date in the README Datasets table.
1. Grocery Products: run the gdown section of `scripts/download_data.sh`. If gdown hits a quota error, stop and ask me to download the file by hand.
2. GP-180: open https://alessiotonioni.github.io/publication/planogram, find the Planogram_Dataset download, and extract it to `data/Planogram_Dataset/` (it must contain `annotations/sX_Y.csv` and `planograms/sX_Y.json`). Apply the fixes from https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2 exactly as that gist describes. Report which files changed.
3. SKU-110K (~12 GB, `http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz`): download it only if the machine has an NVIDIA GPU, or at least 40 GB free disk and I have not said otherwise. Otherwise skip it; it will be done on Colab.
4. Sanity check: load 3 GP-180 shelves with `plano.data.read_gp180_annotation` and `read_tonioni_planogram`. Check that the box counts are plausible, the shelf image paths exist, and every label exists in `list_gallery`. Save one annotated image per shelf to `outputs/sanity/` and look at them.

## 2. Splits (C4). Must happen BEFORE any tuning.
- `scripts/make_splits.py` currently needs the SKU-110K annotations. If SKU-110K was skipped, add a `--skip-sku110k` flag that writes only the GP-180 and gallery splits. Keep everything else unchanged.
- Run it. Then `git add splits/` and commit with the message "C4: hashed splits before tuning", including `MANIFEST.json`.
- The splits are deterministic (seed 437). When Colab later regenerates them, the hashes must match. Write the hashes into the log.

## 3. Experiments. Run only what this hardware can do in reasonable time.
Protocol rules (do not break these): thresholds and alignment parameters are chosen ONLY on gp180_val. Never change a threshold or config value after seeing test numbers. Never report val numbers as test numbers. Keep seeds as configured.

With an NVIDIA GPU (≥ 8 GB), run everything in this order:
`train_detector.py` (stop at 2 GPU-hours), then `evaluate.py --task` a1, a2, a3, tune, a4, a5, a6 (`--hardware "<exact GPU name>"`, then again with `CUDA_VISIBLE_DEVICES=''` and `--hardware "<exact CPU name>"`), ablations, then `error_analysis.py`, then `make_report.py`.

With CPU / MPS only:
- `evaluate.py --task tune`, then a3, then a4, then ablations.
- A5 currently also runs the detector. Add a `--gt-only` option to `evaluate.py` so a5 runs only the ground-truth-box variant, with a unit test. Then run it.
- `error_analysis.py --no-detector`, then `make_report.py`.
- Skip a1, a2, a6 and detector training. They will be done on Colab later.
- Runtime guard: first time 50 crops per method. If SIFT/ORB over the full test crops would take more than 2 h, add a `--max-crops N` option (a seeded subset, the same subset for ALL methods) and record N in `results.json`. Never use different subsets for different methods.

If anything fails, fix real bugs in the code and add a test for each fix. Never edit metric code to make a number pass. If a criterion misses its target, leave it as a gap and write 2–3 lines on why.

## 4. Hand-off
- Create `handoff_<YYYY-MM-DD>.zip` in the repo root. It should contain `splits/`, `outputs/` (results.json, failures/, sanity/), `artifacts/thresholds.json`, `report/`, `env_lock.txt` and the patched gist-fixed GP-180 `annotations/` + `planograms/` (small text files only, no images). Do NOT include dataset images or model weights over 100 MB.
- If Google Drive for desktop is installed, copy the zip to `MyDrive/CSE437/`. Otherwise tell me to upload it there.
- Commit all code changes with clear messages. Do not commit `data/`.
- Append a dated entry to `docs/PROGRESS_LOG.md`: hardware, what ran, every number, pass/gap per criterion, split hashes, and what is left for Colab. Also add a row to `docs/AI_USAGE_LOG.md` (what you did, what failed, what I must verify).
- Finish by printing a short table: criterion | result | pass/gap | ran on.

Ask me only when a download needs a manual click or login, or when a decision would change the protocol. Otherwise proceed.
