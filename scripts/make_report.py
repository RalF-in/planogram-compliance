"""C12: turn outputs/results.json into LaTeX tables for report/main.tex (every number comes from the
evaluation script, C10).

python scripts/make_report.py            # -> report/results_macros.tex, report/tables.tex
Then compile report/main.tex (Overleaf: upload the report/ folder + outputs/failures/montage.jpg).
Missing results are printed as "--" so the draft always compiles.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from plano.config import load_config  # noqa: E402


def f(x, nd=1, pct=False):
    if x is None: return "--"
    return f"{x:.{nd}f}" + (r"\%" if pct else "")


def ok(d):
    if not d or "pass" not in d: return "--"
    return r"\textbf{pass}" if d["pass"] else r"\textit{gap}"


def g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


def acc_rows(R):
    a1, a2, a3, a4, a5 = (R.get(k, {}) for k in ("a1", "a2", "a3", "a4", "a5"))
    a6 = {k: v for k, v in R.items() if k.startswith("a6_")}
    gpu = R.get("a6") or next((v for k, v in a6.items() if "CPU" not in k), {})
    cpu = next((v for k, v in a6.items() if "CPU" in k), {})
    fa = lambda d: f"{f(g(d, 'detection_pct'))} / {f(g(d, 'false_alarm_pct'))}"  # noqa: E731
    return [
        ("A1", "SKU-110K mAP@0.5 ($\\geq$0.80)", f(g(a1, "A1_mAP50"), 3), ok(a1)),
        ("A2", "GP-180 recall@0.5 ($\\geq$85\\%)", f(g(a2, "A2_recall50_pct"), 1, True), ok(a2)),
        ("A3", "top-1 / top-5 ($\\geq$65 / 85\\%)",
         f"{f(g(a3, 'A3', g(a3, 'best') or '', 'top1'))} / {f(g(a3, 'A3', g(a3, 'best') or '', 'top5'))}", ok(a3)),
        ("A4", "unknown rejected ($\\geq$70\\%) / drop ($\\leq$5 pp)",
         f"{f(g(a4, 'unknown_rejected_pct'))} / {f(g(a4, 'drop_pp'))}", ok(a4)),
        ("A5", "violations found / false alarms, GT boxes", fa(a5.get("gt_boxes")), ok(a5.get("gt_boxes"))),
        ("A5", "\\quad same, 48 shelves (no s1\\_29, s3\\_2)", fa(g(a5, "gt_boxes", "excl_s1_29_s3_2")),
         ok(g(a5, "gt_boxes", "excl_s1_29_s3_2"))),
        ("A5", "\\quad oracle: GT boxes + GT labels", fa(a5.get("gt_oracle")), ok(a5.get("gt_oracle"))),
        ("A5", "\\quad detector boxes", fa(a5.get("detector")), ok(a5.get("detector"))),
        ("A6", "s/shelf T4 mean / p95 ($\\leq$5 s)",
         f"{f(g(gpu, 'shelf_latency', 'mean_s'), 2)} / {f(g(gpu, 'shelf_latency', 'p95_s'), 2)}", ok(gpu)),
        ("A6", "s/shelf CPU mean / p95",
         f"{f(g(cpu, 'shelf_latency', 'mean_s'), 2)} / {f(g(cpu, 'shelf_latency', 'p95_s'), 2)}", "--"),
        ("A6", "add-a-SKU, max s ($\\leq$30 s)", f(g(gpu, "add_sku_s_max"), 2), ok(gpu)),
    ]


def tables(R, R1=None):
    """R = current (v2) results; R1 = frozen v1 results (outputs/results_v1.json), shown side by side."""
    a3 = R.get("a3", {})
    out = []
    v2 = acc_rows(R)
    v1 = acc_rows(R1) if R1 else None
    cpu_hw = lambda D: next((v.get("hardware") for k, v in (D or {}).items() if k.startswith("a6_") and "CPU" in k), None)  # noqa: E731
    hw = "; ".join(f"{n} {h}" for n, h in (("v1", cpu_hw(R1)), ("v2", cpu_hw(R))) if h)
    hw = (" CPU times: " + hw.replace("Kaggle CPU Intel(R) Xeon(R) CPU @ 2.00GHz", "Kaggle Intel Xeon 2.0 GHz")
          .replace("CPU Apple M4", "Apple M4 CPU") + ".") if hw else ""
    if v1:
        out.append(r"\begin{table*}[t]\centering\caption{Acceptance criteria on the GP-180 / SKU-110K \emph{test} "
                   r"splits: v1 and v2 (gap-fix round; every v2 setting chosen on validation data). Latency: mean and "
                   r"95th percentile over 100 runs after 5 warm-up runs." + hw + "}"
                   r"\label{tab:acc}\footnotesize\begin{tabular}{@{}llrrl@{}}\toprule Code & Criterion & v1 & v2 & \\ \midrule")
        out += [f"{c} & {t} & {r1} & {r2} & {o2} \\\\" for (c, t, r1, _), (_, _, r2, o2) in zip(v1, v2)]
    else:
        out.append(r"\begin{table}[t]\centering\caption{Acceptance criteria on the GP-180 / SKU-110K \emph{test} splits.}"
                   r"\label{tab:acc}\small\begin{tabular}{@{}llrl@{}}\toprule Code & Criterion & Result & \\ \midrule")
        out += [" & ".join(r) + r" \\" for r in v2]
    out.append(r"\bottomrule\end{tabular}\end{table" + ("*}" if v1 else "}"))
    # ---- method comparison (A3, C5)
    names = {"sift": "SIFT+RANSAC (classical)", "orb": "ORB+RANSAC (classical)", "resnet50": "ResNet-50 (CNN)",
             "dinov2": "DINOv2 ViT-S/14", "clip": "CLIP ViT-B/32"}
    out.append(r"\begin{table}[t]\centering\caption{Recognition on GT crops of GP-180 test shelves (A3, C5).}"
               r"\label{tab:a3}\footnotesize\begin{tabular}{@{}lrrrr@{}}\toprule Method & top-1 & top-5 & ms/crop & MB \\ \midrule")
    for m, d in (g(a3, "A3") or {k: {} for k in names}).items():
        out.append(f"{names.get(m, m)} & {f(d.get('top1'))} & {f(d.get('top5'))} & "
                   f"{f(d.get('latency_ms_per_crop'))} & {f(d.get('index_MB'))} \\\\")
    out.append(r"\bottomrule\end{tabular}\end{table}")
    # ---- ablations (C6)
    out.append(r"\begin{table}[t]\centering\caption{Ablations on GT crops, test split (C6), with the v1 DINOv2 recogniser; "
               r"the v2 pipeline uses CLIP with SIFT re-ranking.}"
               r"\label{tab:abl}\small\begin{tabular}{@{}ccrr@{}}\toprule Gallery aug. & Geom. re-rank & top-1 & top-5 \\ \midrule")
    abl = R.get("ablations") or [{"augment": a, "rerank": r} for a in (True, False) for r in (True, False)]
    for d in abl:
        out.append(f"{'on' if d['augment'] else 'off'} & {'on' if d['rerank'] else 'off'} & "
                   f"{f(d.get('top1'))} & {f(d.get('top5'))} \\\\")
    out.append(r"\bottomrule\end{tabular}\end{table}")
    # ---- error analysis (C7)
    c7 = R.get("C7", {})
    c71 = (R1 or {}).get("C7", {})
    from plano.errors import CAUSES, FIXES
    if c71:
        out.append(r"\begin{table*}[t]\centering\caption{Failures on test shelves by cause (v1 and v2), with the proposed fix (C7).}"
                   r"\label{tab:err}\footnotesize\begin{tabular}{@{}lrrp{11cm}@{}}\toprule Cause & v1 & v2 & Proposed fix \\ \midrule")
    else:
        out.append(r"\begin{table}[t]\centering\caption{Failures on test shelves by cause, with the proposed fix (C7).}"
                   r"\label{tab:err}\footnotesize\begin{tabular}{@{}lrp{4.6cm}@{}}\toprule Cause & $n$ & Proposed fix \\ \midrule")
    for c in CAUSES:
        fix = FIXES[c].replace("%", "\\%")  # (no backslash inside f-string expressions: Python < 3.12)
        v2 = g(c7, 'counts', c) if c7 else '--'
        cols = f"{g(c71, 'counts', c)} & {v2}" if c71 else f"{v2}"
        out.append(f"{c.replace('_', ' ')} & {cols} & {fix} \\\\")
    out.append(r"\bottomrule\end{tabular}\end{table" + ("*}" if c71 else "}"))
    return "\n".join(out)


def macros(R, cfg, R1=None):
    a3 = R.get("a3", {})
    a4 = (R1 or R).get("a4", {})   # Method text describes the v1 cosine threshold; v2 rule is spelled out in Results
    best = g(a3, "best")
    m = {
        "bestMethod": best or "--",
        "bestTopOne": f(g(a3, "A3", best or "", "top1")),
        "threshold": f(g(a4, "threshold"), 3),
        "nCrops": str(g(a3, "n_crops") or "--"),
        "nUnknownCrops": str(g(a4, "n_unknown_crops") or "--"),
        "seed": str(cfg["seed"]),
        "nFailExamples": str(g(R, "C7", "n_examples_saved") or "--"),
    }
    return "\n".join(rf"\newcommand{{\{k}}}{{{v}}}" for k, v in m.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = Path(cfg["paths"]["outputs"]) / "results.json"
    R = json.loads(res.read_text()) if res.exists() else {}
    if not R: print(f"WARNING: {res} not found - writing tables with '--' placeholders")
    r1 = res.parent / "results_v1.json"
    R1 = json.loads(r1.read_text()) if r1.exists() else None
    out = ROOT / "report"; out.mkdir(exist_ok=True)
    (out / "tables.tex").write_text(tables(R, R1))
    (out / "results_macros.tex").write_text(macros(R, cfg, R1))
    print(f"wrote {out/'tables.tex'} and {out/'results_macros.tex'} from {len(R)} result groups")


if __name__ == "__main__":
    main()
