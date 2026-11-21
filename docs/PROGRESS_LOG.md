# Progress log — CSE437 P5 (deadline Thu 26 Nov 2026)

Legend: ✅ done · 🟡 in progress · ⬜ to do · 🔴 behind schedule · 👤 needs a human · 🤖 Claude can do it

**Status 20 Nov:** code side is ahead (C7 script + report draft done early); data/GPU side is **1 day behind** —
nothing has been run on Colab yet. Critical path = 👤 Colab cells 1–8 today.

## Plan (re-planned 20 Nov to absorb the 1-day slip)
| Day | Date | Work | Owner | Status |
|---|---|---|---|---|
| 1 | Thu 19 Nov | Break down brief, schedule, repo scaffold + unit tests, upload to Drive | 🤖 | ✅ |
| 2 | Fri 20 Nov | C7 error-analysis script, report generator, IEEE draft (intro/related work/protocol/method) | 🤖 | ✅ |
| 2 | **Fri 20 Nov** | **Colab set-up, download data (GP-180 manual), `make_splits.py`, detector training ≤ 2 GPU-h** | 👤 | 🔴 ⬜ |
| 3 | Sat 21 Nov | A1, A2; A3 method comparison; threshold tuning on val; A4 | 👤 run · 🤖 debug | ⬜ |
| 4 | Sun 22 Nov | A5 (GT + detector), A6 GPU+CPU, ablations (C6), `error_analysis.py` (C7), `make_report.py` | 👤 run · 🤖 analyse | ⬜ |
| 5 | Mon 23 Nov | Gap fixes, Gradio demo, rehearse viva change (remove 2 SKUs, re-add, edit planogram, report < 15 min) | 👤 · 🤖 | ⬜ |
| 6 | Tue 24 Nov | Fill results/discussion in IEEE report from `results.json`; failure-image captions | 🤖 draft · 👤 review | ⬜ |
| 7 | Wed 25 Nov | Final review, AI-usage appendix, push GitHub repo, every member reads code | 👤 · 🤖 | ⬜ |
| 8 | Thu 26 Nov | Submit | 👤 | ⬜ |

## Requirement tracker
| Code | Item | Implemented | Measured |
|---|---|---|---|
| F1 | Detector + tiled inference | ✅ `detect.py`, `train_detector.py` | ✅ YOLOv8s 0.615 GPU-h (Kaggle T4) |
| F2 | Retrieval: local / CNN / ViT | ✅ `retrieval/` | ✅ A3 (5 methods) |
| F3 | Open-set threshold + geometric re-rank | ✅ | ✅ thr 0.696 (val) |
| F4 | Rows, ordering, alignment, statuses, % | ✅ `shelf.py` (unit-tested) | ✅ A5 |
| F5 | Violation injection | ✅ `inject.py` (unit-tested) | ✅ A5 |
| F6 | Add-a-SKU command | ✅ `scripts/index.py add` | ✅ add-SKU 0.27 s |
| F7 | Annotated image + JSON/CSV | ✅ `report.py`, `demo.py` | ✅ demo |
| A1 | SKU-110K mAP@0.5 ≥ 0.80 | — | gap 0.744 |
| A2 | GP-180 recall@0.5 ≥ 85% | — | gap 77.6% |
| A3 | top-1 ≥ 65%, top-5 ≥ 85% | — | **pass** SIFT 79.7/88.9 |
| A4 | ≥ 70% unknown rejected, ≤ 5 pp drop | — | gap 31.4% / 2.7 pp |
| A5 | ≥ 80% violations, ≤ 10% false alarms | synthetic only: 98.3% / 0.4% | gap GT 90.6/37.2, det 86.5/59.4 |
| A6 | ≤ 5 s/shelf T4, CPU time, add-SKU ≤ 30 s | — | **pass** T4 3.62 s (p95 7.18), CPU 18.3 s, add 0.27 s |
| C4 | Hashed splits before tuning | ✅ code | ✅ committed cceaba0 (gallery fix) |
| C5 | Classical baseline | ✅ SIFT/ORB | ✅ SIFT/ORB in A3 |
| C6 | ≥ 2 ablations | ✅ aug on/off, rerank on/off | ✅ 4 runs |
| C7 | ≥ 10 failure cases, grouped, 1 fix/group | ✅ `error_analysis.py`, `errors.py` (unit-tested, smoke-tested) | ✅ 16 examples, 7 causes |
| C9 | Latency mean/p95 over 100 runs | ✅ `metrics.latency` | ✅ 100 runs |
| C10 | Repo, pinned reqs, configs, seeds, one command each | ✅ (GitHub push pending) | — |
| C11 | Demo CLI + Gradio | ✅ | ⬜ rehearse |
| C12 | IEEE report | 🟡 `report/main.tex` draft + `make_report.py` tables | 🟡 tables generated; text to finish |
| C13 | AI-usage log | 🟡 `docs/AI_USAGE_LOG.md` | 🟡 rows added |

## Log
- **2026-11-19 (run 1, Claude):** Read brief (Project 5 only; Drive sheet shows Groups 2, 3 and 8 on P5). Checked reference repo laitalaj/cvpce for GP-180 csv and Tonioni planogram JSON formats. Wrote the full repo scaffold (~1,100 lines), 11 unit tests passing on CPU with synthetic shelves. Tuned alignment scores on synthetic data (swap handling). Dataset hosts (alessiotonioni.github.io, gist, S3) are blocked from the agent sandbox → data steps must run on Colab. Uploaded `planogram-compliance.zip` + `colab_runbook.ipynb` to Google Drive folder **MyDrive/CSE437** (account rafardin137@gmail.com; folder id 1Qe_ixBv0PfCJHd8HGSNxmGmDAxJJqphL). Next: human runs Colab cells 1–6.
- **2026-11-20 (run 2, Claude):** Checked Drive: no splits/, artifacts/ or outputs/ yet → Day-1 human steps not done (1-day slip, schedule compressed above). Did the next Claude-side work early:
  (1) **C7** `src/plano/errors.py` + `scripts/error_analysis.py`: every test failure assigned to one of 7 causes (missed/false detection, unknown accepted, known rejected, same-/other-category confusion, alignment error), one proposed fix per cause, seeded pick of examples, panels (context | crop | predicted | true gallery image) + `montage.jpg` for the report; merged into `results.json` as `C7`. New unit test → **12/12 tests pass**; end-to-end smoke test on a synthetic mini-dataset (SIFT, no detector) produced panels and montage correctly.
  (2) **C12** `scripts/make_report.py` (acceptance, A3, ablation, error tables + macros from `results.json`; `--` placeholders until runs exist) and `report/main.tex` IEEE draft: abstract, intro/industry context, related work (12 references), datasets & protocol, full method, ethics, limitations; results/discussion marked TODO. Test-compiled (IEEEtran.cls not in sandbox → compile on Overleaf).
  (3) Runbook: added a RESUME cell (restores splits/artifacts/outputs from Drive after a disconnect) and C7 + report cells. README and AI-usage log updated. Commit `Add C7 error analysis, report generator and IEEE draft`. Re-uploaded zip + runbook to Drive.
  No GitHub connector exists in the registry → GitHub push stays a 👤 step (Wed).

- **2026-11-20 (run 3, Claude Code on local Mac — stage: setup, data, splits, review fixes):**
  Hardware: Apple M4 (10 cores, 16 GB), no NVIDIA GPU → CPU/MPS branch locally; GPU work goes to Kaggle (T4).
  Env: Python 3.11 venv, pinned requirements except **numpy 1.26.4** (ultralytics 8.3.40 needs numpy<2 on macOS; now pinned in requirements.txt and on Kaggle). Tests **18/18** pass.
  Data: Grocery Products from the Drive link (7-Zip archive; 10,616 studio images, gallery = 10,545 products after excluding the 71 `Background/` shelf photos). **GP-180:** official zip (vision.deis.unibo.it) unreachable, no Wayback copy → `scripts/prepare_gp180.py` translates the **original Tonioni files bundled in the archive** (`bb/` = 4-corner boxes, `planos/` = Italian keys) to the expected layout, then applies the 2 gist fixes (graph links only: 13 nodes in s2_9, 2 in s4_46). 123 annotation + 123 planogram files → **122 pairs** (official release count could not be checked). Planograms are original, not rebuilt: **118/122** shelves have identical planogram/annotation label multisets; 4 differ (s1_28 [unused], s1_29 [test], s2_26 [val], s3_2 [test]). Sanity check on 3 shelves: boxes align visually, all labels in gallery. Deviation note added to README + report.
  Splits (C4, commit `b3c1890`, before any tuning): gp180_val 20 `5ba88c82…`, gp180_test 50 `e12d6eb2…`, gallery_known 8,436 `d5cb4ca7…`, gallery_unknown 2,109 `d401b970…`. SKU-110K splits will be made on Kaggle.
  Code: `--skip-sku110k`, `--gt-only` (A5), MPS for embeddings, voting SIFT/ORB matcher (one FLANN index, ratio-test votes, top-10 RANSAC, all cores), `configs/kaggle.yaml` (paths only, tested), `kaggle/run_gpu.py`. Kaggle: private dataset `roshaedaf/cse437-p5-data` uploaded; SKU-110K source = `mohamedessam3112002/sku-110k`.
  Running now: threshold tuning on val (DINOv2); SIFT/ORB timing. GitHub: empty private repo `RalF-in/planogram-compliance` created, nothing pushed (push deferred to Wed).

- **2026-11-20 (run 3, stage: tune — local Mac, DINOv2 ViT-S/14 on MPS):** Open-set threshold chosen on **gp180_val only** (known-product index, 8,436 products × 7 views): **threshold = 0.6851** (cosine), unknown rejected **41.3%** at known top-1 drop **3.6 pp** (val known top-1 56.3%). Fixed from now on (`artifacts/thresholds.json`). Likely A4 gap (target ≥ 70% rejected); not changed after seeing this. Also: SIFT/ORB voting matcher timed on the real gallery — SIFT 0.07 s/crop, ORB 1.7 s/crop → all 656 test crops, no `--max-crops`. macOS fork crash in the parallel matcher fixed (threads on macOS, fork on Linux). GitHub: private repo `RalF-in/planogram-compliance`, pushed after each milestone (supersedes the "push deferred" note above).

- **2026-11-20 23:01 (run 3, stage: Kaggle push):** Private datasets `roshaedaf/cse437-p5-data` (Grocery_products + Planogram_Dataset, 1.8 GB) and `roshaedaf/cse437-p5-code` (git archive of `p5/real-data-runs` + local `results.json`/`thresholds.json`) ready. Kernel **https://www.kaggle.com/code/roshaedaf/cse437-p5-gpu-run** v1 (private, T4, internet on; inputs + public `mohamedessam3112002/sku-110k`) pushed 23:01. Plan: pytest → splits with SKU-110K (hash check) → YOLOv8s training (guard 1.6 h) → A1, A2, A5 (GT + detector), error analysis, A6 CPU + GPU, report. **GPU-hour tally: v1 started 23:01** (budget 3 h total).

- **2026-11-20 (run 3, stage: A4 — local Mac, DINOv2, test, val-tuned threshold 0.6851):** unknown rejected **22.7%** (150 unknown crops) — **GAP** (target ≥ 70%); known top-1 51.98% → 50.20%, drop **1.78 pp** (≤ 5 ✓). Gap analysis: (1) Grocery Products has many near-identical variants of the same brand/line, so a held-out product usually has a sibling in the gallery whose DINOv2 similarity is as high as a true match; (2) the studio→shelf domain gap lowers true-match similarity, so known and unknown score distributions overlap and no single cosine threshold separates them within the 5 pp budget; (3) val→test shift: on val the same threshold rejected 41.3%. Possible fix (not applied, protocol): margin/ratio score (top-1 vs top-2 of a different product line) or geometric verification as the open-set score.

- **2026-11-20 23:27 (run 3, stage: Kaggle v1 — FAILED, fixed):** v1 ran 25 min on a Tesla T4 (Kaggle now Python 3.13, torch 2.11.0+cu130). OK: pip, import check, pytest, SKU-110K complete (11,743 images), `make_splits` with SKU-110K — **GP-180/gallery hashes equal the committed ones**. Failed at the first epoch end of training: ultralytics' raytune callback vs Kaggle's newer ray (`ray.train._internal.session._get_session` missing). Also pip took 16.5 min (numpy 1.26.4/scipy 1.13.1 have no cp313 wheels → compiled on GPU time). Fixes: all ultralytics third-party callbacks switched off in `train_detector.py`; new CPU-only kernel `roshaedaf/cse437-p5-wheels` builds the pinned wheels once, GPU kernel installs with `--find-links`. **GPU-hour tally: v1 0.42 h → total 0.42 / 3.0 h.**

- **2026-11-21 (run 3, stage: A3 — local Mac, GP-180 test, ALL 656 GT crops, full gallery 10,545 products):** top-1 / top-5 / ms per crop: **SIFT 63.4 / 83.1 / 119** (voting FLANN + RANSAC), ORB 60.1 / 73.0 / 828, ResNet-50 43.8 / 67.4 / 46, DINOv2 47.9 / 87.2 / 42, **CLIP 61.1 / 89.5 / 35** (embedding methods with SIFT geometric re-rank of the top-5, as configured). No `--max-crops`. **A3 = GAP**: best top-1 (SIFT 63.4) < 65; top-5 ≥ 85 is met by CLIP and DINOv2 but not by SIFT. Gap analysis: errors are dominated by near-identical variants within a product line (same design, different flavour/size), where global embeddings place the right product in the top-5 but not first; local features separate them better (higher top-1) but miss low-texture/blurred crops (lower top-5). The configured method stays DINOv2 (fixed before test; not changed).

- **2026-11-21 ~01:30 (run 3, stage: ablations + A5 (GT boxes) + C7 local):**
  *Ablations (C6, DINOv2, all 656 test crops, top-1/top-5):* aug+rerank 47.9/87.2; aug only 46.6/87.2; rerank only 46.2/84.1; neither 44.7/84.1 → gallery augmentation +3.0 pp top-5, geometric re-rank +1.2–1.5 pp top-1.
  *A5, GT boxes (50 test shelves × 5 injected variants):* violations detected **92.0%** (528/574 ✓ ≥ 80) but false alarms **55.6%** (1,659/2,982 unchanged slots) → **GAP** (≤ 10). False alarms come from recognition errors (a correct slot whose crop is misrecognised is reported as misplaced/unknown).
  *C7 (no detector):* 368 failures: unknown accepted 116, known rejected 50, same-category confusion 64, other-category 138.
  **⚠ Data issue found by C7:** the top confusions are `Food/Tea/49 → Food/Tea/original/49` etc. The Drive copy of Grocery Products contains 21 `original/`/`originals/` sub-folders with **2,144 duplicate (higher-res) studio images of existing products**, not in the official `TrainingFiles.txt` (8,350 products). `list_gallery` indexed them as separate products (10,545). Effects: correct matches to a duplicate count as errors (A3, A5 false alarms) and **879 of the 2,109 held-out "unknown" products still have their duplicate in the gallery** (A4). No shelf annotation/planogram uses these folders. Fix requires regenerating the gallery splits (GP-180 val/test unchanged) and re-tuning on val → asked the user (protocol decision). Kaggle v2 (training, A1, A2) is unaffected.
  `make_report.py` f-string fixed for Python < 3.12.

- **2026-11-21 (run 3, stage: gallery fix — user decision "fix and re-run"):** `list_gallery` now skips `original/`/`originals/` folders → gallery **8,401 products** (8,350 official + 51 extra GP-180 products present in the shelves). Gallery splits regenerated (seed 437): known 6,721 `5d3155e8…`, unknown 1,680 `42323f7e…`; GP-180 val `5ba88c82…` / test `e12d6eb2…` **unchanged**. Committed (`cceaba0`) before re-tuning. All earlier local numbers (tune, A3, A4, ablations, A5-GT, C7) archived in `outputs/invalid_duplicate_gallery/` and are **invalid**; cached indices deleted. Re-run started: tune → A4 → A3 (5 methods, 656 crops) → ablations → A5 (GT) → C7 → report. Kaggle v2 (training, A1, A2) unaffected; its gallery-dependent outputs (A5-detector, C7, A6) will be recomputed with the fixed gallery.

- **2026-11-21 02:30 (run 3, stage: Kaggle v2 results):** kernel v2 (Tesla T4, Python 3.13, torch 2.11.0+cu130, prebuilt pinned wheels → pip 0.5 min) **all steps OK** in 157 min. SKU-110K split hashes: train 3,000 `f286a0ba…`, val 588 `3390dd8f…`, test 500 `382adf49…` (committed); GP-180/gallery hashes matched the committed (pre-fix) ones.
  *F1 training:* YOLOv8s, 12 epochs, imgsz 1024, 3,000 train images, **0.615 GPU-h** (C3 ≤ 2 ✓); Ultralytics val (SKU-110K val, 588 imgs): P 0.898, R 0.865, mAP50 0.925, mAP50-95 0.590.
  *A1:* SKU-110K test (500 imgs, tiled inference, conf 0.25, max_det 600) **mAP@0.5 = 0.744 — GAP** (≥ 0.80). Gap analysis: the A1 protocol scores the deployed detector (conf ≥ 0.25 + tiling), which truncates the PR curve at the confidence threshold and adds tile-border duplicates; Ultralytics' own val (conf 0.001, untiled) gives 0.925 on val. 3,000 of 8,219 train images and 12 epochs (budget) also limit it. Metric code unchanged.
  *A2:* GP-180 test recall@0.5 **77.6%** (509/656 boxes) — **GAP** (≥ 85). GP-180 shelves are 3264×2448 close-ups with few, large products; the detector is trained on dense SKU-110K shelves, so very large/partially cut packages at image borders are missed.
  *A6 (old 10,545-product gallery, see below):* Tesla T4 **3.62 s/shelf** mean (p95 7.18, 100 runs) ✓ ≤ 5; Kaggle CPU (Xeon @ 2.00 GHz) 18.29 s (p95 31.41); add-SKU max 0.27 s (T4) / 0.83 s (CPU) ✓ ≤ 30 → **A6 PASS**. Gallery size affects only the k-NN search (≪ 1% of the time); not re-run (GPU budget).
  *A5-detector / C7 from v2 used the duplicate gallery → superseded; recomputed locally with v2's `best.pt`.*
  **GPU-hour tally: v1 0.42 + v2 2.62 = 3.04 h** (budget 3 h: ~2 min over; no further Kaggle GPU runs).

- **2026-11-21 (run 3, stage: tune + A4 on the fixed gallery — local Mac, DINOv2):** *tune (gp180_val only):* threshold **0.6960**, val unknown rejected 26.8% at known drop 4.6 pp (val known top-1 74.7%). *A4 (test):* unknown rejected **31.4%** (172 unknown crops) — **GAP** (≥ 70); known top-1 72.9% → 70.2%, drop **2.69 pp** ✓. Gap analysis: one global cosine threshold cannot separate unknowns from knowns because held-out products usually have a same-line sibling (same design, different flavour/size) whose DINOv2 similarity is as high as a true match, and studio→shelf shift lowers true-match scores; the 5 pp budget forces a threshold that rejects only the least similar unknowns. Fix (not applied — would change the method after test): margin score top-1 − top-2 over different product lines, or SIFT inlier count as the open-set score.

- **2026-11-21 04:35 (run 3, stage: A3 + ablations + A5 (GT) + C7 on the fixed gallery — local Mac):**
  *A3 (GP-180 test, all 656 GT crops, gallery 8,401 products, no `--max-crops`):* top-1 / top-5 / ms per crop / index MB: **SIFT 79.7 / 88.9 / 54 / 2,036** (voting FLANN + RANSAC), ORB 75.8 / 83.2 / 615 / 258, ResNet-50 54.7 / 76.2 / 37 / 2,518, DINOv2 70.3 / 92.7 / 45 / 2,127, CLIP 77.4 / 92.7 / 37 / 2,157 (embeddings with SIFT re-rank of top-5, as configured). **A3 PASS** (SIFT meets both ≥ 65 top-1 and ≥ 85 top-5). The configured pipeline method stays DINOv2 (fixed before test).
  *Ablations (C6, DINOv2, 656 crops, top-1/top-5):* aug+rerank 70.3/92.7; aug only 68.4/92.7; rerank only 68.3/91.8; neither 64.9/91.8 → augmentation +0.9 pp top-5 / +2–3 pp top-1, re-rank +1.9–3.4 pp top-1.
  *A5, GT boxes (50 test shelves × injected variants):* violations detected **90.6%** (522/576 ✓ ≥ 80); false alarms **37.2%** (1,106/2,972 unchanged slots) → **GAP** (≤ 10). Gap analysis: every recognition error on an unchanged slot (top-1 70% for DINOv2 + open-set rejections) is reported as a misplaced/unknown product; the alignment itself adds none (C7: alignment_error 0). Fix: score slots with the SIFT/CLIP top-1 or require a margin before raising a violation.
  *C7 (GT boxes, DINOv2):* 262 failures: unknown accepted 118, known rejected 58, same-category confusion 85, other-category 1 — the duplicate-gallery confusions are gone; top confusions are true near-identical variants (Milk/19→26, Tea/71→74).
  Next: A5 with detector boxes + C7 with detector, locally with Kaggle v2 `best.pt`.

- **2026-11-21 (run 3, stage: A5 detector + C7 detector — local Mac, Kaggle v2 `best.pt`, fixed gallery):**
  *A5, detector boxes:* violations detected **86.5%** (498/576 ✓ ≥ 80); false alarms **59.4%** (1,765/2,972) → **GAP** (≤ 10). On top of the recognition errors seen with GT boxes (37.2%), missed boxes (A2 recall 77.6%) leave planogram slots empty and extra or split boxes add items that are not in the planogram; both are reported as violations.
  *C7 (detector, DINOv2, 50 test shelves):* 2,777 failures: false detection 2,367, missed detection 148, unknown accepted 118, known rejected 58, same-category confusion 85, other-category 1, alignment error 0; 16 examples saved in `outputs/failures/`. Main fix: GP-specific detector fine-tuning (large close-up packages) and NMS/tiling tuned on val, then the recognition fixes above.
  Kaggle A1/A2/A6 merged into `outputs/results.json` (`scripts/merge_kaggle.py`; gallery-dependent Kaggle entries not merged). `make_report.py` reads the Kaggle A6 keys.

- **2026-11-21 05:00 (run 3, stage: FINAL — Part C):**
  *Hardware:* local Apple M4 MacBook Air (10 cores, 16 GB, MPS) for tuning, A3, A4, A5 (GT + detector), ablations, C7; Kaggle Tesla T4 (kernel https://www.kaggle.com/code/roshaedaf/cse437-p5-gpu-run, private) for training, A1, A2, A6. **GPU-hours: v1 0.42 + v2 2.62 = 3.04 h** (budget 3 h, ~2 min over through the failed v1).
  *Split hashes (sha256, seed 437):* gp180_val `5ba88c82…`, gp180_test `e12d6eb2…`, gallery_known `5d3155e8…` (6,721), gallery_unknown `42323f7e…` (1,680), sku110k_train `f286a0ba…` (3,000), sku110k_val `3390dd8f…` (588), sku110k_test `382adf49…` (500).

  | Criterion | Result | Pass/gap | Ran on |
  |---|---|---|---|
  | A1 SKU-110K mAP@0.5 ≥ 0.80 | 0.744 (500 test imgs) | gap | Kaggle T4 |
  | A2 GP-180 recall@0.5 ≥ 85% | 77.6% (509/656) | gap | Kaggle T4 |
  | A3 top-1 ≥ 65 / top-5 ≥ 85 | SIFT 79.7 / 88.9 (656 crops; CLIP 77.4/92.7, DINOv2 70.3/92.7) | **pass** | local M4 |
  | A4 unknown rejected ≥ 70% / drop ≤ 5 pp | 31.4% / 2.69 pp (thr 0.696 from val) | gap | local M4 |
  | A5 violations ≥ 80% / false alarms ≤ 10%, GT boxes | 90.6% / 37.2% | gap | local M4 |
  | A5 same, detector boxes | 86.5% / 59.4% | gap | local M4 (Kaggle weights) |
  | A6 ≤ 5 s/shelf (T4), add-SKU ≤ 30 s | 3.62 s mean (p95 7.18); add-SKU 0.27 s | **pass** | Kaggle T4 |
  | A6 CPU time (reported) | 18.29 s mean (p95 31.41) | — | Kaggle CPU Xeon 2.0 GHz |
  | C3 training ≤ 2 GPU-h | 0.615 h, 12 epochs | **pass** | Kaggle T4 |
  | C6 ablations | aug +2–3 pp top-1, re-rank +1.9–3.4 pp top-1 | done | local M4 |
  | C7 failures | 2,777 (detector) / 262 (GT); 16 examples, fix per cause | done | local M4 |

  Gap analyses: see the A1/A2 (Kaggle v2), A4 and A5 entries above. Handoff `build/handoff_2026-11-21.zip` (5.5 MB: splits, results.json, failures, sanity, thresholds, report, env locks, gist-fixed GP-180 annotations/planograms as text, this log) built; **Drive upload left to the user** — the Drive connector only takes inline base64, impractical for 5.5 MB, and no Drive sync client is installed.

- **2026-11-21 (run 4 = v2 gap-fix round, docs/CLAUDE_CODE_PROMPT_FIXES.md; stage: setup + E1.3):** v1 numbers frozen in `outputs/results_v1.json` (+ `artifacts/thresholds_v1.json`, `outputs/failures_v1/`). Code: `detector.eval` (A1 only: conf 0.001 + its own tiling), `Detector.with_cfg`, `scripts/select_v2.py` (all v2 choices on val), `plano/openset.py` (E2 rules + tuner, 4 unit tests), A5 now reports all 50 shelves and the 48 without s1_29/s3_2 plus a GT-label oracle.
  *E1.3 — pipeline detector on gp180_val (20 shelves, 230 GT boxes), Kaggle v2 `best.pt`, local Mac:* recall@0.5 / false detections per shelf: v1 (tile 1024, conf 0.25) **77.8% / 54.0**; tiling off conf 0.25: 77.8 / 9.9; tiling off conf 0.05: **93.9 / 29.8**; tile 2048 conf 0.05: 93.5 / 83.6 (full grid in `outputs/select/det_gp.json`). Tiling never adds recall on GP-180 close-ups — it only adds split/duplicate boxes (the C7 false detections). Rule (max recall s.t. false det/shelf ≤ v1) → **tiling off, conf 0.05** in `configs/`. Note: conf is at the bottom of the prescribed grid (0.05–0.4).
  *Limitation for the report (E1.5):* measured from the v2 kernel log (unique file names): **364 / 3,000 train images (12.1%) and 66 / 588 val images (11.2%)** were skipped in training/validation (the review estimated ~6%) ("Read-only file system": Ultralytics tried to re-save corrupt JPEGs inside the read-only symlinked Kaggle input). No retraining.

- **2026-11-21 (run 4, stage: E4 — pipeline recogniser on gp180_val, local Mac):** top-1 / top-5 on the 230 gp180_val GT crops (gallery: all 8,401 products): DINOv2 74.3 / 95.7; **DINOv2 + SIFT re-rank (v1 pipeline) 77.4 / 95.7**; CLIP 77.0 / 96.1; **CLIP + SIFT re-rank 79.1 / 96.1** → chosen on val: `retrieval.method: clip` (re-rank stays on). The test A3 table was not used. A4/A5 v2 use CLIP.

- **2026-11-21 (run 4, stage: E2 — open-set rule on gp180_val, CLIP + SIFT re-rank, known-products gallery, local Mac):** 174 known / 56 unknown val crops, objective as v1 (max unknown rejection, known top-1 drop ≤ 5 pp): (i) cosine 33.9% at 3.4 pp (t 0.665); (ii) margin top-1 − top-2 26.8% at 3.4 pp; (iii) SIFT RANSAC inliers vs the top-1 gallery image 46.4% at 4.6 pp (t 21); **(iv) reject if cos < 0.576 OR inliers < 21: 50.0% at 4.6 pp** → chosen: `openset.rule: cosine_or_inliers`, thresholds in `artifacts/thresholds.json` (`clip:cosine_or_inliers`; v1 `dinov2` key kept). Even the best rule reaches 50% on val, so A4 ≥ 70% is not expected on test. Unit tests: `tests/test_openset.py`.

- **2026-11-21 (run 4, stage: A4 v2 on test — once, local Mac):** CLIP + SIFT re-rank, rule `cosine_or_inliers` (t_cos 0.576, t_inl 21, from val): unknown rejected **59.9%** (172 unknown crops; v1 31.4%), known top-1 77.9% → 70.5%, drop **7.4 pp** → **GAP** on both (≥ 70%, ≤ 5 pp). Gap analysis: on val the same rule rejected 50.0% at 4.6 pp — the val set has only 174 known / 56 unknown crops, so the inlier threshold (21) sits close to many test knowns' inlier counts (low-texture or blurred shelf crops), and the drop overshoots on test; a larger val set or a smoother rule (e.g. logistic fit on both scores) would reduce this variance. Not re-tuned (protocol).

- **2026-11-21 (run 4, stage: E3 — A5 v2 + C7 v2 on test, once, local Mac; CLIP + SIFT re-rank, rule cosine_or_inliers, detector conf 0.05 / no tiling, Kaggle v2 `best.pt`):** violations found / false alarms, all 50 shelves (48 without s1_29, s3_2):
  *Oracle, GT boxes + GT labels (E3.2):* **95.1 / 7.5 — pass** (95.5 / 3.9). The alignment/scoring stage alone meets A5; the two shelves whose planogram differs from the shelf (sanity check) account for 117 of the 224 oracle false alarms.
  *GT boxes, v2 recogniser:* 92.5 / **34.4** (92.6 / 30.2) — GAP (v1: 90.6 / 37.2; v1 on 48 shelves not computed in v1).
  *Detector boxes, v2:* 85.2 / **43.8** (84.8 / 41.2) — GAP (v1: 86.5 / 59.4).
  Gap analysis: since the oracle passes, every remaining false alarm comes from recognition (CLIP top-1 ≈ 78% on known crops + open-set rejections of correct products) and, with the detector, from extra/missing boxes. A5 ≤ 10% needs recognition top-1 well above 90% on shelf crops.
  *C7 v2 (detector, 50 shelves):* 1,710 failures (v1 2,777): false detection 1,441 (v1 2,367), missed detection 57 (v1 148), unknown accepted 69 (v1 118), known rejected 95 (v1 58), same-category 47 (v1 85), other-category 1, alignment 0; 16 examples in `outputs/failures/` (v1 kept in `outputs/failures_v1/`).

- **2026-11-21 (run 4, stage: E1 — Kaggle v3, Tesla T4, no training, 1.04 GPU-h):** all steps OK; all split hashes (GP-180, gallery, SKU-110K) equal the committed MANIFEST.
  *E1.2 (SKU-110K val, seeded 300 images, conf_eval 0.001):* AP@0.5 tiling off **0.918**, tile 1024 0.763, tile 2048 0.894 → `detector.eval.tiling: off` (committed to configs).
  *A1 (test, 500 imgs, once):* mAP@0.5 **0.930 — PASS** (v1 0.744). The v1 gap came from the evaluation path (conf 0.25 truncating the PR curve + native-resolution tiles the model never saw in training), not from the detector.
  *A2 (test, pipeline detector conf 0.05, no tiling):* recall@0.5 **91.5% — PASS** (600/656; v1 77.6%).
  *A6 (T4, v2 pipeline: CLIP + SIFT re-rank + inlier open-set check):* **4.76 s/shelf** mean (p95 7.19, 100 runs), add-SKU max 0.23 s → **PASS** (v1 3.62 s). Slower than v1 because conf 0.05 yields more boxes and every crop gets a SIFT inlier check. CPU A6 not re-run for v2 (v1 CPU 18.3 s, in `results_v1.json`).
  **GPU-hour tally: v1 0.42 + v2 2.62 + v3 1.04 = 4.08 h** (v3 inference allowance ≤ 1.5 h per the gap-fix brief).

- **2026-11-21 (run 4, stage: FINAL v2 — gap-fix round complete):** results merged into `outputs/results.json` (v2; `select_v2` holds every val selection), v1 frozen in `outputs/results_v1.json`; report tables show v1 | v2 side by side; a "Gap-fix round (v2)" paragraph was added to the Results section of `report/main.tex` (team text kept unchanged).

  | Criterion | v1 | v2 | Pass/gap (v2) | Chosen on (val) | Ran on |
  |---|---|---|---|---|---|
  | A1 mAP@0.5 ≥ 0.80 | 0.744 | **0.930** | **pass** | SKU-110K val (300 imgs): eval tiling off, conf 0.001 | Kaggle T4 (v3) |
  | A2 recall@0.5 ≥ 85% | 77.6% | **91.5%** | **pass** | gp180_val: conf 0.05, tiling off | Kaggle T4 (v3) |
  | A3 top-1 / top-5 ≥ 65 / 85 | 79.7 / 88.9 (SIFT) | unchanged (not re-run) | **pass** | — | Mac M4 |
  | A4 rejected ≥ 70% / drop ≤ 5 pp | 31.4 / 2.7 | 59.9 / 7.4 | gap | gp180_val: CLIP+SIFT re-rank, cos < 0.576 OR inliers < 21 | Mac M4 |
  | A5 GT boxes, 50 shelves (48) | 90.6 / 37.2 | 92.5 / 34.4 (92.6 / 30.2) | gap | gp180_val (recogniser + rule) | Mac M4 |
  | A5 oracle GT boxes + labels, 50 (48) | — | 95.1 / 7.5 (95.5 / 3.9) | **pass** | — (diagnostic) | Mac M4 |
  | A5 detector boxes, 50 (48) | 86.5 / 59.4 | 85.2 / 43.8 (84.8 / 41.2) | gap | gp180_val (detector + recogniser + rule) | Mac M4 (Kaggle `best.pt`) |
  | A6 s/shelf T4 ≤ 5, add-SKU ≤ 30 s | 3.62 (p95 7.18), 0.27 s | 4.76 (p95 7.19), 0.23 s | **pass** | — | Kaggle T4 (v3) |
  | A6 CPU s/shelf | 18.29 | not re-run | — | — | Kaggle CPU (v1) |
  | C7 failures (detector) | 2,777 | 1,710 | done (16 examples) | — | Mac M4 |

  GPU-hours: 0.42 + 2.62 + 1.04 = **4.08 h** (v3 = inference only, ≤ 1.5 h allowed by the gap-fix brief). Remaining gaps: A4 (val→test variance of the inlier threshold) and A5 (recognition errors; the oracle shows alignment meets the target).

- **21 Nov — team Results/Discussion text in the report.** `report/results_discussion.tex` and `docs/VIVA_RUNBOOK.md` copied from MyDrive/CSE437. In `main.tex`, the Results, Ablations and Error-analysis sections were replaced by `\input{results_discussion}`; the failure figure (`fig:fail`) stays in `main.tex`. The team's hard-coded acceptance, A3 and ablation tables were replaced by the generated ones (`tab:acc`, `tab:a3`, `tab:abl`, `tab:err`), and the references were renamed to match (`tab:acceptance`→`tab:acc`, `tab:ablation`→`tab:abl`, `tab:errors`→`tab:err`, `fig:failures`→`fig:fail`). The ablation rows come from results.json `ablations` (68.4 and 68.3). The v2 "--" were filled from the v2 test results in outputs/results.json. "About 6%" skipped images was corrected to the measured 12% (364/3,000).

- **21 Nov — lead's closing items (no new tuning, no test-based choices).**
  1. *Latency (C9/A6), final v2 pipeline, 100 runs after 5 warm-up:* T4 (logged in the v2 Kaggle run) **4.76 s mean / 7.19 s p95**. CPU, re-run on this Mac: **Apple M4, 10 CPU cores, CUDA/MPS hidden so the detector and CLIP both run on CPU (checked)**: **1.96 s mean / 2.79 s p95**, add-a-SKU 0.14 s. The CPU is faster than the Kaggle T4 host, probably because SIFT re-ranking and the inlier check are CPU-bound and the Kaggle Xeon is slow. Stored as `a6_CPU Apple M4 (10 cores, MacBook)` in outputs/results.json; `a6` stays the T4 result. The acceptance-table caption names the CPU hardware for v1 (Kaggle Xeon 2.0 GHz) and v2 (M4).
  2. *C3 wording:* training 0.615 T4-h (within the 2 h detector limit and 3 h C3). The 4.08 T4-h of kernel time (0.42 failed + 2.62 v1 + 1.04 v2) is listed separately as mostly inference/evaluation.
  3. *Ablation caption:* says the v1 DINOv2 recogniser is used, and that the v2 pipeline uses CLIP + SIFT re-rank.
  4. *VIVA_RUNBOOK:* output goes to `outputs/` (or `--out`). The recogniser is CLIP + SIFT re-rank. The build step uses `--all-products`. The removal step uses `index.py remove --label`. All commands were checked with `--help`.
  5. *PDF:* `tectonic report/main.tex` compiles with no errors and **5 pages, below the 6–8 required** (content decision for the team). Overfull boxes were fixed: the acceptance and error tables are now full width (`table*`), the A3 table uses footnotesize, and the AI-log table is narrower. Underfull warnings remain in the narrow AI-log columns. The AI-log "Verified by team" cells still show [TODO].
  6. *Drive upload:* not done by Claude. The connector only accepts inline base64, which is impractical for a 0.96 MB PDF, so the user uploads report/main.pdf as CSE437_P5_report_draft.pdf.

## Links
- Drive folder: https://drive.google.com/drive/folders/1Qe_ixBv0PfCJHd8HGSNxmGmDAxJJqphL
- Colab runbook / code zip: see Drive folder (re-uploaded 20 Nov; links below updated each run)
