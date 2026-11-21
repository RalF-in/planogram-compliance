Gap-fix round (project lead review of handoff_2026-11-21). Goal: close or honestly explain the A1, A2, A4 and A5 gaps. Rules: every new choice is made on VALIDATION data only (SKU-110K val, gp180_val), then test is run ONCE. Keep all v1 numbers in results.json under "v1" (copy the current file to outputs/results_v1.json first) — the report shows v1 and v2 side by side. Do not change the committed splits. Log a PROGRESS_LOG entry after each step.

## E1 — Detector inference settings (A1, A2). No retraining. Kaggle GPU, about 45 min.
Diagnosis: during training, Ultralytics reports SKU-110K val mAP50 = 0.925, but A1 on test = 0.744. There are two likely causes in our evaluation path:
(a) `Detector` uses conf = 0.25 when computing AP. That truncates the precision/recall curve; AP is normally computed with conf ≈ 0.001.
(b) Tiled inference feeds 1024-px tiles at native resolution, but the model was trained on whole images resized to 1024. Objects in tiles therefore appear 2–3× larger than in training. NMS then mixes them with the global pass, which produces split/duplicate boxes. This also matches the 2,367 false detections in C7.
Do this:
1. Add `detector.conf_eval: 0.001` (used only by `a1`) and keep `detector.conf` for the deployed pipeline.
2. On SKU-110K **val** (a seeded subset of 300 images is fine), compute AP@0.5 for tiling off vs on (tile 1024 and tile 2048 at overlap 0.2). Pick the best → `configs/default.yaml`.
3. On **gp180_val**, choose `detector.conf` (grid 0.05–0.4) and the tiling setting. Maximise recall@0.5, subject to false detections per shelf being no worse than v1.
4. Then run a1, a2, a5 (detector variant), a6 (GPU) and error_analysis on test once. GPU time is not limited by C3 for inference, but keep it under 1.5 h.
5. Also note in the log that about 6% of SKU-110K train images were skipped during training ("Read-only file system", Ultralytics tried to fix JPEGs in a symlinked input). This goes in the report as a limitation. No retraining.

## E2 — Open-set rule (A4). Mac, CPU/MPS, reuse the cached indexes.
v1 uses one global cosine threshold. On val it rejects only 27% of unknowns at a 4.6-point drop, so this rule cannot reach 70%. Compare these unknown-scores on **gp180_val** with the same tune_threshold objective (≤ 5-point known top-1 drop, maximise rejection):
- (i) top-1 cosine (v1)
- (ii) margin = top-1 − top-2 cosine, counting only top-2 candidates from a different product
- (iii) SIFT RANSAC inlier count between the crop and the top-1 gallery image (geometric verification)
- (iv) a simple combination, e.g. reject if (i) < t1 OR (iii) < t3, with the grid chosen on val

Pick the best on val, commit it plus `thresholds.json`, then run a4 on test once. Add unit tests for the new scoring.

## E3 — A5 diagnostics and re-run. Mac.
1. Missing from v1: report A5 on all 50 test shelves AND on the 48 without s1_29 and s3_2.
2. Oracle diagnostic: A5 with GT boxes + GT labels (perfect recognition). This isolates the alignment/scoring stage from recognition errors, so the report can explain the 37% false-alarm rate (v1, GT boxes).
3. Re-run A5 (GT-box variant) with the E2 open-set rule. A5 with the detector variant comes from E1.

## E4 — Recognition method for the pipeline. Optional, Mac.
The pipeline method (dinov2) was fixed before testing. On **gp180_val only**, compare dinov2, clip, and dinov2 + SIFT re-rank top-5 as the pipeline recogniser (top-1 on val crops). If another method wins on val, use it for A4/A5 v2 and state this in the log. Do NOT choose based on the test A3 table.

## Finish
- Merge everything into `outputs/results.json` (v2) and keep `outputs/results_v1.json`.
- Run `make_report.py` and push to GitHub.
- Build `handoff_<date>_v2.zip` and upload it to MyDrive/CSE437 (or tell me to).
- Final table: criterion | v1 | v2 | pass/gap | chosen on (val set) | ran on.
