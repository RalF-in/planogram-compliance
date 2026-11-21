# Viva runbook — live change (C11) · target < 15 min · rehearse Mon 23 Nov

Brief: instructor removes 2 products from the gallery → team re-adds them with the indexing command → instructor hand-edits a planogram → team produces the compliance report in < 15 min.

## Before the viva (once)
1. `git pull` on the demo laptop; activate venv; `python -m pytest -q tests` → all pass.
2. Pre-build the gallery index: `python scripts/index.py build --config configs/default.yaml`.
3. Put `best.pt` in `artifacts/detector/` (from Kaggle output, not in git).
4. Open the Gradio demo once to warm up models: `python scripts/demo.py --gradio`.
5. Keep a printed copy of these commands. Check the exact CLI flags with `--help` and correct this sheet if they differ.

## Live sequence (time budget)
| # | Step | Command | Budget |
|---|---|---|---|
| 1 | Instructor deletes 2 product images from the gallery | — | 1 min |
| 2 | Show they are now unknown on a shelf containing them | `python scripts/demo.py --image <shelf> --planogram <json>` | 2 min |
| 3 | Re-add each product | `python scripts/index.py add --image <path/to/product.jpg> --label <id>` (×2) | 1 min |
| 4 | Instructor edits the planogram JSON (swap/remove/insert) | text editor | 3 min |
| 5 | Run the compliance report | same as step 2 | 1 min |
| 6 | Open annotated image + JSON/CSV; explain each violation | `outputs/demo/` | 4 min |
| | Buffer | | 3 min |

## Rehearsal checklist (each member does it once, timed)
- [ ] Member 1 ____ min  - [ ] Member 2 ____ min  - [ ] Member 3 ____ min
- [ ] Held-out shelf from the TEST split, not seen during tuning
- [ ] Explain: open-set rule, alignment, why A1/A2/A4/A5 missed (gap analysis)
- [ ] Every member can explain every file in `src/plano/` (C13)

## Likely viva questions (prepare 1-line answers)
1. Why is SIFT best on top-1 but DINOv2 in the pipeline? (fixed before test; v2 choice on val only)
2. How were thresholds chosen? (gp180_val only, C4 splits committed first)
3. Why do false alarms stay high in A5? (oracle diagnostic: recognition errors)
4. What is mAP vs recall here, and why did tiling hurt? (scale mismatch)
5. GPU budget? (training 0.615 GPU-h on Kaggle T4)
