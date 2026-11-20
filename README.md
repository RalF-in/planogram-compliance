# Retail Shelf Planogram Compliance with Open-Set SKU Recognition (CSE437 · Project 5)

Shelf image + planogram → detect every facing (F1) → identify it against a one-image-per-product
gallery or call it `unknown` (F2, F3) → group into rows and align with the planogram (F4) →
annotated image + JSON/CSV compliance report (F7). New products are added with one command (F6).

## One command each (C10)
| Step | Command |
|---|---|
| Data | `bash scripts/download_data.sh` (GP-180 is a manual download, see script) |
| Splits (+SHA-256) | `python scripts/make_splits.py` |
| Train detector | `python scripts/train_detector.py` |
| Build index | `python scripts/index.py build --method dinov2` |
| Add a SKU | `python scripts/index.py add --image <front.jpg> --label <Food/Cat/id>` |
| Evaluate (all numbers) | `python scripts/evaluate.py --task all` |
| Error analysis (C7) | `python scripts/error_analysis.py` |
| Report tables (C12) | `python scripts/make_report.py` → `report/` |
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
