"""
Build the paper's main table (Table II) and ablation table (Table IV) rows from the
paired results of the old runs (results/rq/rq2_paired.csv) and the new runs
(outputs/rerun/rq_combined/rq2_paired.csv, outputs/rerun/rq_ablation/rq2_paired.csv).

The ResNet-50 seed-42 pair is taken from the rerun only. Prints LaTeX rows and a
per-pair CSV (outputs/rerun/paper_pairs.csv) that the text numbers are read from.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCH = {"ResNet-50": "ResNet-50", "DenseNet-121": "DenseNet-121", "ViT-B/16 (GAP)": "ViT-GAP"}
RUN_PREFIX = {"ResNet-50": "r50", "DenseNet-121": "d121", "ViT-GAP": "vit_gap_ft"}
RUN_DIRS = [ROOT / "results" / "runs", ROOT / "outputs" / "rerun" / "runs"]
COLS = [("classification", "macro_auroc"), ("classification", "macro_ap"),
        ("occlusion", "pointing_hit"), ("occlusion", "eib"), ("occlusion", "iou_mean"),
        ("occlusion", "drop_inside_norm"),
        ("gradcam", "pointing_hit"), ("gradcam", "eib"), ("gradcam", "iou_mean")]


def find_run(name, prefer_new):
    dirs = RUN_DIRS[::-1] if prefer_new else RUN_DIRS
    for d in dirs:
        if (d / name / "cls_test" / "test_metrics.json").is_file():
            return d / name
    raise FileNotFoundError(name)


def macro_ap(run_dir):
    return json.loads((run_dir / "cls_test" / "test_metrics.json").read_text())["macro_average_precision"]


def load_pairs():
    old = pd.read_csv(ROOT / "results" / "rq" / "rq2_paired.csv")
    old = old[~((old.arch == "ResNet-50") & (old.seed == 42))]
    new = pd.read_csv(ROOT / "outputs" / "rerun" / "rq_combined" / "rq2_paired.csv")
    new = new[new.variant.isin(["union-softplus"])] if "variant" in new else new
    d = pd.concat([old, new], ignore_index=True)
    d["arch"] = d["arch"].map(lambda a: ARCH.get(a, a))
    d = d.drop_duplicates(["arch", "seed", "method", "metric"], keep="last")
    rows = []
    for (arch, seed), g in d.groupby(["arch", "seed"]):
        rec = {"arch": arch, "seed": int(seed)}
        for _, r in g.iterrows():
            key = f"{r.method}:{r.metric}"
            rec[key + ":a"], rec[key + ":b"] = r.a, r.b
            rec[key + ":diff"], rec[key + ":lo"], rec[key + ":hi"] = r["diff"], r.ci_low, r.ci_high
        prefix = RUN_PREFIX[arch]
        new_run = arch == "ResNet-50" and seed == 42 or seed == 44
        a = macro_ap(find_run(f"{prefix}_base_s{seed}", new_run))
        b = macro_ap(find_run(f"{prefix}_l1_s{seed}", new_run))
        rec["classification:macro_ap:a"], rec["classification:macro_ap:b"] = a, b
        rec["classification:macro_ap:diff"] = b - a
        rows.append(rec)
    return pd.DataFrame(rows).sort_values(["arch", "seed"])


def fmt(x, digits=3):
    return f"{x:.{digits}f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.{digits}f}"


def main():
    pairs = load_pairs()
    out = ROOT / "outputs" / "rerun" / "paper_pairs.csv"
    pairs.to_csv(out, index=False)
    print("pairs:", pairs[["arch", "seed"]].values.tolist())
    for arch in ("ResNet-50", "DenseNet-121", "ViT-GAP"):
        g = pairs[pairs.arch == arch]
        n = len(g)
        cells = {"a": [], "b": [], "d": []}
        for method, metric in COLS:
            key = f"{method}:{metric}"
            a, b, diff = g[key + ":a"], g[key + ":b"], g[key + ":diff"]
            cells["a"].append(f"{fmt(a.mean())}$\\pm${fmt(a.std(ddof=1), 3)}")
            cells["b"].append(f"{fmt(b.mean())}$\\pm${fmt(b.std(ddof=1), 3)}")
            k = int((diff > 0).sum())
            cells["d"].append(f"{'+' if diff.mean() >= 0 else '$-$'}{fmt(abs(diff.mean()))} ({k}/{n})")
        print(f"% {arch}: seeds {g.seed.tolist()}")
        print(f"\\multirow{{3}}{{*}}{{{arch}}} & $\\mathcal{{L}}_{{\\mathrm{{cls}}}}$ & " + " & ".join(cells["a"]) + r" \\")
        print(r" & $+\lambda\mathcal{L}_{\mathrm{loc}}$ & " + " & ".join(cells["b"]) + r" \\")
        print(r" & $\Delta$ & " + " & ".join(cells["d"]) + r" \\ \hline")
    print("\n% per-pair: AUROC diff [CI], occl EIB diff, occl point diff, GC EIB diff")
    for _, r in pairs.iterrows():
        print(f"% {r.arch} s{r.seed}: dAUROC {r['classification:macro_auroc:diff']:+.4f} "
              f"[{r['classification:macro_auroc:lo']:+.4f},{r['classification:macro_auroc:hi']:+.4f}] "
              f"dAP {r['classification:macro_ap:diff']:+.4f} occEIB {r['occlusion:eib:diff']:+.4f} "
              f"[{r['occlusion:eib:lo']:+.4f},{r['occlusion:eib:hi']:+.4f}] occPt {r['occlusion:pointing_hit:diff']:+.4f} "
              f"[{r['occlusion:pointing_hit:lo']:+.4f},{r['occlusion:pointing_hit:hi']:+.4f}] "
              f"dropin {r['occlusion:drop_inside_norm:diff']:+.4f} gcEIB {r['gradcam:eib:diff']:+.4f} "
              f"guided occEIB {r['occlusion:eib:b']:.4f}")


if __name__ == "__main__":
    main()
