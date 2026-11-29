"""
Single-column data figure for the paper.

(a) Positive rate per finding, training split vs official test set (log scale), as a
    dumbbell: class imbalance and the train/test prevalence shift.
(b) Mean consensus box area per finding on the test set (% of the image), with the
    macro mean (= EIB of a uniform map).

    python scripts/make_data_figure.py --output docs/tex/paper/data_overview.pdf
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "data" / "protocols" / "vindr_s8515_exttest_v1"
TRAIN_C, TEST_C = "#2a78d6", "#eb6834"  # categorical slots 1-2 (validated)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
N_TEST = 3000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "docs" / "tex" / "paper" / "data_overview.pdf"))
    parser.add_argument("--records", default=str(ROOT / "outputs" / "rerun" / "runs" / "r50_base_s42" /
                                                  "loc_test_occlusion" / "test_localization_records.csv"))
    args = parser.parse_args()

    summary = pd.read_csv(PROTOCOL / "split_summary.csv")
    train = summary[summary.split == "train"].set_index("finding")["positive_rate"] * 100
    test_counts = json.loads((PROTOCOL / "external_test_metadata.json").read_text())["positive_images"]
    test = pd.Series(test_counts) / N_TEST * 100
    area = pd.read_csv(args.records).groupby("finding")["box_area"].mean() * 100
    macro_area = area.mean()

    order = train.sort_values().index.tolist()  # rarest at the bottom
    y = np.arange(len(order))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 7, "axes.edgecolor": GRID, "axes.linewidth": 0.6,
                         "xtick.color": MUTED, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(3.5, 2.55), sharey=True,
                                   gridspec_kw={"width_ratios": [1.55, 1], "wspace": 0.08})

    for i, f in enumerate(order):
        ax1.plot([train[f], test[f]], [i, i], color=GRID, linewidth=1.6, zorder=1, solid_capstyle="round")
    ax1.scatter(train[order], y, s=16, color=TRAIN_C, edgecolor="white", linewidth=0.8, zorder=3, label="Train (12,750)")
    ax1.scatter(test[order], y, s=16, color=TEST_C, edgecolor="white", linewidth=0.8, zorder=3, label="Test (3,000)")
    ax1.set_xscale("log")
    ax1.set_xlim(0.25, 25)
    ax1.set_xticks([0.3, 1, 3, 10])
    ax1.set_xticklabels(["0.3", "1", "3", "10"])
    ax1.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax1.set_xlabel("Positive images (%)", color=MUTED)
    ax1.set_yticks(y)
    ax1.set_yticklabels(order)
    ax1.grid(axis="x", color=GRID, linewidth=0.5)
    ax1.set_axisbelow(True)
    ax1.set_title("(a) Class prevalence", fontsize=7, color=INK, loc="left")
    ax1.legend(loc="upper left", frameon=False, fontsize=6, handletextpad=0.2, borderaxespad=0.1)

    ax2.barh(y, area[order], height=0.55, color=TRAIN_C, alpha=0.85)
    ax2.axvline(macro_area, color=MUTED, linewidth=0.7)
    ax2.text(macro_area + 0.3, len(order) - 0.6, f"mean {macro_area:.1f}%", color=MUTED, fontsize=6, va="center")
    ax2.set_xlim(0, 11)
    ax2.set_xticks([0, 5, 10])
    ax2.set_xlabel("Mean box area (% image)", color=MUTED)
    ax2.grid(axis="x", color=GRID, linewidth=0.5)
    ax2.set_axisbelow(True)
    ax2.set_title("(b) Test box size", fontsize=7, color=INK, loc="left")
    for ax in (ax1, ax2):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(-0.6, len(order) - 0.4)

    fig.subplots_adjust(left=0.265, right=0.985, top=0.93, bottom=0.14)
    out = Path(args.output)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=300)
    table = pd.DataFrame({"train_pct": train[order], "test_pct": test[order], "test_box_area_pct": area[order]})
    table.round(2).to_csv(out.with_suffix(".csv"))
    print(table.round(2).to_string())
    print("macro box area %:", round(macro_area, 2))


if __name__ == "__main__":
    main()
