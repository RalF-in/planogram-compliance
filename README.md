# Retail Shelf Planogram Compliance with Open-Set SKU Recognition (CSE437 · Project 5)

Shelf image + planogram → detect every facing (F1) → identify it against a one-image-per-product
gallery or call it `unknown` (F2, F3) → group into rows and align with the planogram (F4) →
annotated image + JSON/CSV compliance report (F7). New products are added with one command (F6).

**Built with:** Python, PyTorch, Ultralytics YOLOv8 (detector fine-tuned on SKU-110K), DINOv2 and CLIP via open_clip (retrieval), OpenCV (SIFT/ORB baselines), SciPy (Hungarian matching), Gradio (demo), pytest, LaTeX (IEEE report). Trained and evaluated on Kaggle and Colab T4 GPUs.

**Results on held-out test data:** detection 0.930 mAP@0.5 (up from 0.744), best retrieval 79.7% top-1 on GP-180 test shelves, unknown-product rejection 59.9% (up from 31.4%). The code was written with Claude and Claude Code; [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md) records what was delegated and what I checked.

## One command each (C10)
| Step | Command |
|---|---|
| Data | `bash scripts/download_data.sh`, then `python scripts/prepare_gp180.py` (GP-180, see deviation note) |
| Splits (+SHA-256) | `python scripts/make_splits.py` |
| Train detector | `python scripts/train_detector.py` |
| Build index | `python scripts/index.py build --method dinov2` |
| Add a SKU | `python scripts/index.py add --image <front.jpg> --label <Food/Cat/id>` |
| Evaluate (all numbers) | `python scripts/evaluate.py --task all` |
| Error analysis (C7) | `python scripts/error_analysis.py` |
| Report tables (C12) | `python scripts/make_report.py` → `report/` |
| Report PDF (C12) | `cd report && pdflatex main.tex` (twice). Figures are not in git (C14): `outputs/failures/montage.jpg` comes from `scripts/error_analysis.py`; `report/fig_demo_s1_14.jpg` is the demo's annotated output for test shelf s1_14. The final PDF and figures are in the team Drive folder. |
| Demo | `python scripts/demo.py --image <shelf.jpg> --planogram <sX_Y.json>` or `--gradio` |
| Unit tests | `python -m pytest -q tests` |

Colab: open `colab_runbook.ipynb` (T4 GPU) and run top to bottom.

## Layout
```
configs/default.yaml   all paths, seeds, thresholds (no hard-coded values)
src/plano/data.py      GP-180 csv, Tonioni planogram json, gallery, SKU-110K -> YOLO
src/plano/splits.py    hashed split lists, seeded 20% open-set hold-out
src/plano/detect.py    YOLOv8 + tiled inference + NMS                         (F1)
src/plano/retrieval/   local.py SIFT/ORB+RANSAC (classical baseline, C5), embed.py ResNet50/DINOv2/CLIP,
                       index.py cosine k-NN, add/remove SKU, threshold tuning (F2, F3, F6)
src/plano/augment.py   blur / colour jitter / perspective / glare of the studio image
src/plano/shelf.py     rows (tilt-corrected), Needleman-Wunsch alignment, slot statuses (F4)
src/plano/inject.py    seeded swap/remove/insert violation generator + A5 scorer (F5)
src/plano/report.py    annotated image, JSON/CSV report                        (F7)
src/plano/errors.py    failure causes + proposed fix per cause         (C7)
src/plano/metrics.py   AP@0.5, recall@IoU, latency mean/p95                    (A1, A2, C9)
```

## Datasets (C2) — fill in the download date when you download
| Dataset | URL | Version | Downloaded | Licence |
|---|---|---|---|---|
| Grocery Products (George & Floerkemeier 2014) | https://drive.google.com/file/d/1vvB1hvKhr4pE8zUpPImlogA6kof-kLVN | as hosted | YYYY-MM-DD | research use |
| GP-180 annotations + planograms (Tonioni & Di Stefano 2017) | https://alessiotonioni.github.io/publication/planogram (+ fixes gist laitalaj/09778eab…) | 2017 | YYYY-MM-DD | research use |
| SKU-110K (Goldman et al. 2019) | https://github.com/eg4000/SKU110K_CVPR19 | SKU110K_fixed | YYYY-MM-DD | academic/non-commercial |

Dataset images are **not** committed (C14); `data/` is git-ignored.

**Deviation from brief (GP-180 source).** The official GP-180 zip (vision.deis.unibo.it) was unreachable
on 2026-11-20 (no Wayback copy). `scripts/prepare_gp180.py` builds `data/Planogram_Dataset/` from the
original Tonioni files bundled in the Grocery Products Drive archive (`bb/sX_Y.csv` = 4 box corners,
`planos/sX_Y.json` with Italian keys `oggetti`/`grafo`). It is a format translation only (box = min/max of the
corners; keys renamed; label paths made relative to `Training/`), followed by the two laitalaj gist fixes
(pinned revisions; they change graph links only: 13 nodes in s2_9, 2 in s4_46). The copy has 123 annotation
and 123 planogram files (122 pairs; `s1_10` has no annotation, `s2_29` no planogram); the official release
count could not be checked. The planograms are **original**, not rebuilt from GT: on 118/122 shelves the
planogram label multiset equals the annotated one; 4 differ (`s1_28`, `s1_29`, `s2_26`, `s3_2`; see
`outputs/sanity/gp180_consistency.json`, written by `scripts/sanity_check.py`). Boxes/labels verified visually
on 3 shelves (`outputs/sanity/`). A5 stays valid because violations are injected into the planogram.

Local (macOS) numpy is pinned to 1.26.4: ultralytics 8.3.40 requires numpy<2 on darwin; the same pin is used on Kaggle.

## Protocol
* Splits are generated once by `make_splits.py` with seed 437 and hashed (`splits/*.sha256`, `splits/MANIFEST.json`);
  every loader verifies the hash. Commit `splits/` before any tuning.
* GP-180: 20 validation / 50 test shelves. Open-set threshold and alignment scores are chosen on validation only.
* Open-set: 20% of gallery products (seeded) removed from the gallery; their crops must be rejected (A4).
* Gallery: exactly one studio image per product + synthetic augmentations; no classifier is trained.

## Planogram compliance semantics
Per planogram slot: `correct` (aligned to the same SKU), `misplaced` (aligned to a different SKU),
`unknown` (aligned to a crop rejected by the open-set threshold), `missing` (no detection aligned).
Detections not aligned to any slot are listed as `extra`. Compliance % = correct / slots.
Row matching uses the Hungarian algorithm on alignment scores, so missing rows or a flipped row order do not break it.

## Reference code
Data formats were checked against github.com/laitalaj/cvpce (MIT). No code was copied.
