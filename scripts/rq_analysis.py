"""
Run the RQ1 and RQ2 analysis on a folder of evaluated runs.

    python scripts/rq_analysis.py outputs/modal_runs/volume --output-dir outputs/rq \
        --exclude 'vitgap_*'

Several roots can be given, each optionally labelled with its source, e.g.
    python scripts/rq_analysis.py modal=outputs/modal_runs/volume local=outputs/ext/runs ...
Runs are only paired within one source (same model, seed and source).

Only runs with res/config.json are used; model, λ, L_loc variant, dilation and seed
are read from the config.
RQ1 uses the models in --rq1-models (ResNet-50, DenseNet-121 by default); RQ2 uses
every model in --models.

Outputs (in --output-dir):
    runs.csv                         runs that were used
    rq1_<method>_long.csv            run x finding table
    rq1_<method>_{architecture,correlation,intervention}.csv, rq1_<method>.md
    rq2_paired.csv, rq2_per_finding.csv, rq2_seed_summary.csv, rq2.md
"""

import argparse
from fnmatch import fnmatch
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import rq1, rq2
from src.analysis.rq_data import collect_runs, long_table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("roots", nargs="+", help="Folders that contain the runs, optionally 'label=path'")
    parser.add_argument("--output-dir", default="outputs/rq")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument(
        "--exclude", default="",
        help="Comma-separated globs of run names to skip (e.g. 'vitgap_*' for runs trained with the CNN recipe)",
    )
    parser.add_argument(
        "--rq1-models", default="resnet50,densenet121",
        help="Models used for RQ1 (comma-separated model names); RQ2 uses every model",
    )
    parser.add_argument(
        "--models", default="resnet50,resnet50_dilated,densenet121,vit_b_16_gap",
        help="Models kept for the whole analysis (comma-separated model names)",
    )
    parser.add_argument(
        "--include", default="",
        help="Comma-separated globs of run names to keep (default: all)",
    )
    parser.add_argument(
        "--variants", default="",
        help="Comma-separated L_loc variants to keep besides baselines (e.g. 'union-softplus'; default: all)",
    )
    parser.add_argument(
        "--lambdas", default="",
        help="Comma-separated λ values to keep (0 = baseline; default: all)",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    runs = collect_runs(args.roots)
    if runs.empty:
        raise SystemExit(f"No runs with res/config.json found in {args.roots}")
    included = [p.strip() for p in args.include.split(",") if p.strip()]
    if included:
        runs = runs[runs["run"].apply(lambda name: any(fnmatch(name, p) for p in included))]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if variants:
        runs = runs[(runs["lambda"] == 0) | runs["variant"].isin(variants)]
    lambdas = [float(v) for v in args.lambdas.split(",") if v.strip()]
    if lambdas:
        runs = runs[runs["lambda"].isin(lambdas)]
    excluded = [p.strip() for p in args.exclude.split(",") if p.strip()]
    if excluded:
        drop = runs["run"].apply(lambda name: any(fnmatch(name, p) for p in excluded))
        print(f"Skipping {int(drop.sum())} runs from --exclude: {runs.loc[drop, 'run'].tolist()}")
        runs = runs[~drop]
    keep = [m.strip() for m in args.models.split(",") if m.strip()]
    dropped = runs.loc[~runs["model"].isin(keep), "run"].tolist()
    if dropped:
        print(f"Skipping {len(dropped)} runs with other models: {dropped}")
    runs = runs[runs["model"].isin(keep)]
    if runs.empty:
        raise SystemExit("No runs left after filtering")
    if runs["loss"].nunique() > 1:
        print("WARNING: runs use different classification losses:")
        print(runs.groupby("loss")["run"].apply(list).to_string())

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    runs.drop(columns=["loss"]).to_csv(output / "runs.csv", index=False)
    print(runs[["source", "run", "arch", "variant", "lambda", "seed"]].to_string(index=False))

    methods = ["gradcam", "occlusion"] if args.split == "test" else ["gradcam"]
    rq1_models = [m.strip() for m in args.rq1_models.split(",") if m.strip()]
    rq1_runs = runs[runs["model"].isin(rq1_models)]
    for method in methods:
        table, missing = long_table(rq1_runs, args.split, method)
        if missing:
            print(f"[{method}] missing results, skipped: {missing}")
        if table.empty or table.loc[table["lambda"] == 0, "arch"].nunique() < 2:
            print(f"[{method}] RQ1 needs baselines from at least 2 architectures")
            continue
        arch = rq1.architecture_table(table)
        corr = rq1.correlation_table(table, n_boot=args.n_boot)
        intervention = rq1.intervention_table(table)
        table.to_csv(output / f"rq1_{method}_long.csv", index=False)
        arch.to_csv(output / f"rq1_{method}_architecture.csv")
        corr.to_csv(output / f"rq1_{method}_correlation.csv", index=False)
        intervention.to_csv(output / f"rq1_{method}_intervention.csv", index=False)
        report = rq1.to_markdown(arch, corr, intervention, args.split, method)
        (output / f"rq1_{method}.md").write_text(report, encoding="utf-8")
        print(report)

    if args.split == "test":
        paired = rq2.paired_table(runs, n_boot=args.n_boot)  # findings come from the prediction files
        per_finding = rq2.per_finding_table(runs)
        summary = rq2.seed_summary(paired)
        paired.to_csv(output / "rq2_paired.csv", index=False)
        per_finding.to_csv(output / "rq2_per_finding.csv", index=False)
        summary.to_csv(output / "rq2_seed_summary.csv", index=False)
        report = rq2.to_markdown(paired, per_finding, summary)
        (output / "rq2.md").write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
