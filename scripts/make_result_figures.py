"""
Result figures for the paper (single-column, print quality).

rq1_within_finding.pdf: AUROC vs occlusion EIB of the six CNN baselines, one point per
    run and finding. A short least-squares segment per finding shows the within-finding
    trend; the dashed line is the pooled fit across all 84 points.
rq2_gain_by_finding.pdf: per-finding EIB gain of the guided model (mean over the eight
    backbone-seed pairs, whiskers +-1 SD) against the mean test box area, for Grad-CAM
    (a) and occlusion (b). Anatomically fixed findings are highlighted.

    python scripts/make_result_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "tex" / "paper"
RQ = ROOT / "outputs" / "rerun" / "rq_combined"
if not RQ.exists():
    RQ = ROOT / "results" / "rerun_rq" / "combined"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # categorical slots 1-3, validated all-pairs
GREY = "#c9c8c3"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FIXED = ("Cardiomegaly", "Aortic enlargement")
SHORT = {"Aortic enlargement": "Aortic enl.", "Pleural effusion": "Pl. effusion",
         "Pleural thickening": "Pl. thickening", "Pulmonary fibrosis": "Pulm. fibrosis"}
PREFIX = {"ResNet-50": "r50", "DenseNet-121": "d121", "ViT-GAP": "vit_gap_ft"}


def style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 7, "axes.edgecolor": GRID, "axes.linewidth": 0.6, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def finish(ax):
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def rq1_figure():
    d = pd.read_csv(RQ / "rq1_occlusion_long.csv")
    d = d[d["lambda"] == 0]
    corr = pd.read_csv(RQ / "rq1_occlusion_correlation.csv")
    row = corr[(corr.cls_metric == "auroc") & (corr.loc_metric == "eib")].iloc[0]

    fig, ax = plt.subplots(figsize=(3.5, 2.45))
    x_all, y_all = d.auroc.to_numpy(), d.eib.to_numpy()
    slope, icept = np.polyfit(x_all, y_all, 1)
    xs = np.array([x_all.min() - 0.01, x_all.max() + 0.01])
    ax.plot(xs, icept + slope * xs, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)

    highlight = {"Calcification": (BLUE, "o"), "Pleural effusion": (AQUA, "s"), "Cardiomegaly": (ORANGE, "^")}
    for finding, g in d.groupby("finding"):
        colour, marker = highlight.get(finding, (GREY, "o"))
        main = finding in highlight
        ax.scatter(g.auroc, g.eib, s=15 if main else 9, color=colour, marker=marker, alpha=1.0 if main else 0.8,
                   edgecolor="white", linewidth=0.5, zorder=4 if main else 2, label=finding if main else None)
        if g.auroc.std() > 0:
            b, a = np.polyfit(g.auroc, g.eib, 1)
            gx = np.array([g.auroc.min(), g.auroc.max()])
            ax.plot(gx, a + b * gx, color=colour if main else "#9a9893", linewidth=1.3 if main else 0.8,
                    zorder=5 if main else 3, solid_capstyle="round")
    ax.scatter([], [], s=9, color=GREY, label="Other findings (11)")
    ax.legend(loc="lower right", frameon=False, fontsize=6, handletextpad=0.2, borderaxespad=0.2,
              labelspacing=0.3)
    m = lambda v: f"{v:.2f}".replace("-", "\u2212")
    ax.text(0.02, 0.97, f"pooled $\\rho$ = {m(row.pooled_spearman)} (dashed line)\n"
            f"within finding (solid segments): mean $\\rho$ = {m(abs(row.within_finding_spearman) if abs(row.within_finding_spearman) < 0.005 else row.within_finding_spearman)}, "
            f"95% CI [{m(row.within_ci_low)}, {m(row.within_ci_high)}]",
            transform=ax.transAxes, fontsize=6, color=INK, va="top")
    ax.set_xlabel("Per-finding AUROC")
    ax.set_ylabel("Occlusion EIB")
    finish(ax)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.16)
    save(fig, "rq1_within_finding")


def occlusion_by_finding(arch, seed):
    new = (arch == "ResNet-50" and seed == 42) or seed == 44
    dirs = [ROOT / "outputs" / "rerun" / "runs", ROOT / "results" / "rerun_runs", ROOT / "results" / "runs"]
    if not new:
        dirs = dirs[::-1]

    def table(name):
        for base in dirs:
            path = base / name / "loc_test_occlusion" / "test_localization_by_finding.csv"
            if path.is_file():
                return pd.read_csv(path).set_index("finding")
        raise FileNotFoundError(name)

    p = PREFIX[arch]
    return table(f"{p}_l1_s{seed}")["eib"] - table(f"{p}_base_s{seed}")["eib"]


def rq2_figure():
    pairs = pd.read_csv(ROOT / "results" / "rerun_rq" / "paper_pairs.csv")[["arch", "seed"]]
    occ = pd.concat([occlusion_by_finding(a, s).rename(f"{a}{s}") for a, s in pairs.values], axis=1)
    pf = pd.read_csv(RQ / "rq2_per_finding.csv")
    if "variant" in pf:
        pf = pf[pf.variant == "union-softplus"]
    gc = pf.pivot_table(index="finding", columns=["arch", "seed"], values="delta_eib")
    area = pd.read_csv(OUT / "data_overview.csv", index_col=0)["test_box_area_pct"]
    if gc.shape[1] != 8 or occ.shape[1] != 8:
        raise SystemExit(f"expected 8 pairs, got {gc.shape[1]} (Grad-CAM) and {occ.shape[1]} (occlusion)")

    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.2), gridspec_kw={"wspace": 0.38})
    panels = [("(a) Grad-CAM", gc), ("(b) Occlusion", occ)]
    for ax, (title, table) in zip(axes, panels):
        mean, sd = table.mean(axis=1), table.std(axis=1, ddof=1)
        findings = area.index
        for f in findings:
            colour = ORANGE if f in FIXED else BLUE
            ax.errorbar(area[f], mean[f], yerr=sd[f], fmt="o", ms=3.6, color=colour, ecolor=colour,
                        elinewidth=0.8, capsize=0, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
        ax.axhline(0, color=MUTED, linewidth=0.6, zorder=1)
        rho = spearmanr(area[findings], mean[findings]).correlation
        ax.text(0.04, 0.97, f"$\\rho$ = {rho:.2f}", transform=ax.transAxes, fontsize=6, color=INK, va="top")
        ax.set_title(title, fontsize=7, color=INK, loc="left")
        ax.set_xlabel("Mean box area (% image)")
        ax.set_xlim(0, 10.8)
        finish(ax)
        for f, (dx, ha) in {"Cardiomegaly": (-0.35, "right"), "Aortic enlargement": (0.35, "left"),
                            "ILD": (0.35, "left")}.items():
            ax.text(area[f] + dx, mean[f], SHORT.get(f, f), fontsize=6, color=INK, ha=ha, va="center")
    axes[0].set_ylabel("EIB gain ($\\lambda$=1 minus $\\lambda$=0)")
    axes[0].set_ylim(-0.05, 0.75)
    axes[1].set_ylim(-0.03, 0.20)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.9, bottom=0.18)
    save(fig, "rq2_gain_by_finding")
    out = pd.DataFrame({"box_area_pct": area, "gradcam_mean": gc.mean(axis=1), "gradcam_sd": gc.std(axis=1),
                        "occlusion_mean": occ.mean(axis=1), "occlusion_sd": occ.std(axis=1)})
    out.round(4).to_csv(OUT / "rq2_gain_by_finding.csv")
    print(out.round(3).sort_values("box_area_pct"))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)
    print("saved", OUT / f"{name}.pdf")


if __name__ == "__main__":
    style()
    rq1_figure()
    rq2_figure()
