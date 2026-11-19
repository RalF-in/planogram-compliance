# Progress log — CSE437 P5 (deadline Thu 26 Nov 2026)

Legend: ✅ done · 🟡 in progress · ⬜ to do · 👤 needs a human · 🤖 Claude can do it

## Plan
| Day | Date | Work | Owner | Status |
|---|---|---|---|---|
| 1 | Thu 19 Nov | Break down brief, schedule, repo scaffold + unit tests | 🤖 | ✅ |
| 1 | Thu 19 Nov | Colab set-up, download Grocery Products + SKU-110K, manual GP-180 download | 👤 | ⬜ |
| 2 | Fri 20 Nov | `make_splits.py` (hash + commit), detector training ≤ 2 GPU-h | 👤 (Colab) | ⬜ |
| 3 | Sat 21 Nov | A1, A2; A3 method comparison (SIFT/ORB/ResNet50/DINOv2/CLIP) | 👤 run · 🤖 debug | ⬜ |
| 3 | Sat 21 Nov | Threshold tuning on val, A4 | 👤 run · 🤖 analyse | ⬜ |
| 4 | Sun 22 Nov | A5 (GT boxes + detector), A6 GPU+CPU, ablations (C6) | 👤 run · 🤖 analyse | ⬜ |
| 4 | Sun 22 Nov | Error-analysis script + ≥10 failure images grouped by cause (C7) | 🤖 script · 👤 run | ⬜ |
| 5 | Mon 23 Nov | Gap fixes, Gradio demo, rehearse viva change (remove 2 SKUs, re-add, edit planogram, report < 15 min) | 👤 · 🤖 | ⬜ |
| 6 | Tue 24 Nov | IEEE report draft 6–8 pp (from `outputs/results.json`) | 🤖 draft · 👤 review | ⬜ |
| 7 | Wed 25 Nov | Final review, AI-usage appendix, push GitHub repo, every member reads code | 👤 · 🤖 | ⬜ |
| 8 | Thu 26 Nov | Submit | 👤 | ⬜ |

## Requirement tracker
| Code | Item | Implemented | Measured |
|---|---|---|---|
| F1 | Detector + tiled inference | ✅ `detect.py`, `train_detector.py` | ⬜ |
| F2 | Retrieval: local / CNN / ViT | ✅ `retrieval/` | ⬜ |
| F3 | Open-set threshold + geometric re-rank | ✅ | ⬜ |
| F4 | Rows, ordering, alignment, statuses, % | ✅ `shelf.py` (unit-tested) | ⬜ |
| F5 | Violation injection | ✅ `inject.py` (unit-tested) | ⬜ |
| F6 | Add-a-SKU command | ✅ `scripts/index.py add` | ⬜ |
| F7 | Annotated image + JSON/CSV | ✅ `report.py`, `demo.py` | ⬜ |
| A1 | SKU-110K mAP@0.5 ≥ 0.80 | — | ⬜ |
| A2 | GP-180 recall@0.5 ≥ 85% | — | ⬜ |
| A3 | top-1 ≥ 65%, top-5 ≥ 85% | — | ⬜ |
| A4 | ≥ 70% unknown rejected, ≤ 5 pp drop | — | ⬜ |
| A5 | ≥ 80% violations, ≤ 10% false alarms | synthetic only: 98.3% / 0.4% | ⬜ |
| A6 | ≤ 5 s/shelf T4, CPU time, add-SKU ≤ 30 s | — | ⬜ |
| C4 | Hashed splits before tuning | ✅ code | ⬜ commit |
| C5 | Classical baseline | ✅ SIFT/ORB | ⬜ |
| C6 | ≥ 2 ablations | ✅ aug on/off, rerank on/off | ⬜ |
| C7 | ≥ 10 failure cases | ⬜ script | ⬜ |
| C9 | Latency mean/p95 over 100 runs | ✅ `metrics.latency` | ⬜ |
| C10 | Repo, pinned reqs, configs, seeds, one command each | ✅ (GitHub push pending) | — |
| C11 | Demo CLI + Gradio | ✅ | ⬜ rehearse |
| C12 | IEEE report | ⬜ | — |
| C13 | AI-usage log | 🟡 `docs/AI_USAGE_LOG.md` | — |

## Log
- **2026-11-19 (run 1, Claude):** Read brief (Project 5 only; Drive sheet shows Groups 2, 3 and 8 on P5). Checked reference repo laitalaj/cvpce for GP-180 csv and Tonioni planogram JSON formats. Wrote the full repo scaffold (~1,100 lines), 11 unit tests passing on CPU with synthetic shelves. Tuned alignment scores on synthetic data (swap handling). Dataset hosts (alessiotonioni.github.io, gist, S3) are blocked from the agent sandbox → data steps must run on Colab. Next: human runs Colab cells 1–6.
