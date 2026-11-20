#!/usr/bin/env bash
# Live progress view: bash scripts/status.sh   (refreshes every 30 s; Ctrl+C to stop)
cd "$(dirname "$0")/.."
while true; do
  clear
  echo "=== CSE437 P5 status  $(date '+%a %H:%M:%S')"
  echo
  echo "--- local jobs"
  ps -Ao etime,command | grep -E "[P]ython scripts/(evaluate|error_analysis|make_report)\.py" | \
    sed -E 's#^ *([^ ]+) .*/Python (.*)#  running \1: \2#; s#--config [^ ]+ ##' | cut -c1-110
  [ -z "$(pgrep -f 'scripts/(evaluate|error_analysis|make_report)\.py')" ] && echo "  (none)"
  for f in $(ls -t outputs/logs/*.log 2>/dev/null | head -1); do
    echo "  latest log: $f"
    tail -c 400 "$f" | tr '\r' '\n' | grep -v '^\s*$' | tail -1 | cut -c1-110 | sed 's/^/    /'
  done
  echo
  echo "--- Kaggle kernel (https://www.kaggle.com/code/roshaedaf/cse437-p5-gpu-run)"
  kaggle kernels status roshaedaf/cse437-p5-gpu-run 2>&1 | tail -1 | sed 's/^/  /'
  echo
  echo "--- results so far (outputs/results.json)"
  .venv/bin/python - <<'EOF'
import json, pathlib
p = pathlib.Path("outputs/results.json")
R = json.loads(p.read_text()) if p.exists() else {}
f = lambda x: f"{x:.1f}" if isinstance(x, (int, float)) else str(x)
ok = lambda r: "PASS" if r.get("pass") else "gap"
if "tune" in R: print(f"  tune (val): thr {R['tune']['threshold']:.3f}, unknown rejected {f(R['tune']['unknown_rejected'])}%")
if "a1" in R: print(f"  A1 mAP@0.5 {R['a1']['A1_mAP50']:.3f}  [{ok(R['a1'])}]")
if "a2" in R: print(f"  A2 recall@0.5 {f(R['a2']['A2_recall50_pct'])}%  [{ok(R['a2'])}]")
if "a3" in R:
    for m, v in R["a3"]["A3"].items(): print(f"  A3 {m:9s} top1 {f(v['top1'])}  top5 {f(v['top5'])}")
    print(f"  A3 best={R['a3']['best']}  [{ok(R['a3'])}]")
if "a4" in R: print(f"  A4 unknown rejected {f(R['a4']['unknown_rejected_pct'])}%, drop {f(R['a4']['drop_pp'])} pp  [{ok(R['a4'])}]")
for k, v in R.get("a5", {}).items():
    if isinstance(v, dict) and "detection_pct" in v:
        print(f"  A5 {k:14s} detected {f(v['detection_pct'])}%, false alarms {f(v['false_alarm_pct'])}%  [{ok(v)}]")
for k, v in R.items():
    if k.startswith("a6_"): print(f"  A6 {k[3:]}: {v['shelf_latency']['mean_s']:.2f} s/shelf, add-SKU {v['add_sku_s_max']:.2f} s")
for r in R.get("ablations", []): print(f"  ablation aug={r['augment']} rerank={r['rerank']}: top1 {f(r['top1'])}")
EOF
  echo
  echo "--- latest PROGRESS_LOG entry"
  awk '/^- \*\*20/{e=$0; next} /^## Links/{exit} {if(e!="")e=e"\n"$0} END{print e}' docs/PROGRESS_LOG.md | cut -c1-220
  sleep 30
done
