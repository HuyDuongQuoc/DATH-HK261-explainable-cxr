"""
Framework figure (Fig. 1), vector PDF with embedded image panels.

0 Annotation (training image, three readers) -> label y and union mask U
1 Model: radiograph -> backbone -> CAM A_c (linear head per cell) -> z_c = mean(A_c) -> sigmoid
2 Objective: L = L_cls(z, y) + lambda * L_loc(A, U), lambda = 0 (control) or 1 (guided)
3 Evaluation on the official test set: classification (AUROC, AP) and Grad-CAM / occlusion
  localization against the consensus box, feeding RQ1 and RQ2.

    python scripts/make_framework_figure.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "tex" / "figures"
OUT = ROOT / "docs" / "tex" / "paper" / "framework"
TRAIN, TEST = FIG / "case_train", FIG / "case_aortic"

BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, LINE = "#0b0b0b", "#52514e", "#8a8882"
PANEL_BG, PANEL_EDGE = "#f6f5f2", "#d6d4ce"
W, H = 100, 47.8


CANVA = "--canva" in __import__("sys").argv  # plain-text math for tools without TeX math fonts


def plain(text):
    """Turn the mathtext used in this figure into plain Unicode (for Canva import)."""
    import re
    if not CANVA:
        return text
    for a, b in [("\\mathcal{L}", "L"), ("\\lambda", "λ"), ("\\sigma", "σ"), ("\\Delta", "Δ"),
                 ("\\geq", "≥"), ("\\times", "×"), ("\\cdot", "·"), ("\\,", " "), ("\\sum_s", "Σ"),
                 ("\\mathrm{mean}", "mean"), ("\\mathrm{softplus}", "softplus")]:
        text = text.replace(a, b)
    text = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", text)
    text = re.sub(r"_\{([^}]*)\}", r"_\1", text)
    return text.replace("$", "")


def setup():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
                         "font.size": 7, "mathtext.fontset": "stix"})
    fig = plt.figure(figsize=(7.16, 7.16 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def panel(ax, x0, y0, x1, y1, title):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.8",
                                facecolor=PANEL_BG, edgecolor=PANEL_EDGE, linewidth=0.7, zorder=0))
    ax.text(x0 + 0.8, y1 - 0.7, plain(title), fontsize=7.5, fontweight="bold", color=INK, va="top", ha="left")


def box(ax, x0, y0, x1, y1, text, edge=LINE, lw=0.8, size=6.6, weight="normal", fill="white"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.5",
                                facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))
    ax.text((x0 + x1) / 2, (y0 + y1) / 2, plain(text), fontsize=size, color=INK, ha="center", va="center",
            linespacing=1.25, fontweight=weight, zorder=3)


def image(ax, path, x0, y0, size, label=None, label_below=True, edge=None):
    img = np.asarray(Image.open(path).convert("RGB"))
    ax.imshow(img, extent=(x0, x0 + size, y0, y0 + size), zorder=2, interpolation="lanczos")
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=edge or PANEL_EDGE, linewidth=0.6, zorder=3))
    if label:
        y = y0 - 0.45 if label_below else y0 + size + 0.45
        ax.text(x0 + size / 2, y, plain(label), fontsize=6.3, color=INK, ha="center",
                va="top" if label_below else "bottom", linespacing=1.15)


def arrow(ax, points, colour=LINE, lw=0.9, label=None, label_at=None, label_ha="center"):
    xs, ys = zip(*points)
    ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=colour, linewidth=lw, zorder=1,
            solid_capstyle="round", solid_joinstyle="round")
    ax.annotate("", xy=points[-1], xytext=points[-2],
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, mutation_scale=7, shrinkA=0, shrinkB=0),
                zorder=4)
    if label:
        lx, ly = label_at
        ax.text(lx, ly, plain(label), fontsize=6.3, color=colour if colour != LINE else MUTED, ha=label_ha, va="center",
                zorder=5, bbox=dict(facecolor=PANEL_BG, edgecolor="none", pad=0.3))


def main():
    fig, ax = setup()

    # ---------------- panels
    panel(ax, 0.4, 24.0, 25.6, 45.6, "0  Annotation (training images)")
    panel(ax, 26.4, 24.0, 64.6, 45.6, "1  Model")
    panel(ax, 65.4, 24.0, 99.6, 45.6, "2  Objective")
    panel(ax, 0.4, 0.4, 99.6, 22.6, "3  Evaluation (official test set)")

    # ---------------- 0 annotation
    image(ax, TRAIN / "t2_readers.png", 1.6, 28.6, 10.5, "three readers'\nboxes")
    box(ax, 14.6, 36.2, 24.6, 41.6, "label $y_c$\nmajority vote\n($\\geq$2 of 3 readers)", edge=BLUE, lw=1.0)
    image(ax, TRAIN / "t3_union_U.png", 16.6, 26.6, 6.2, None)
    ax.text(23.2, 29.7, plain("union\nmask $U$"), fontsize=6.3, color=INK, ha="left", va="center", linespacing=1.15)
    arrow(ax, [(12.1, 36.5), (13.3, 36.5), (13.3, 38.9), (14.6, 38.9)])
    arrow(ax, [(12.1, 32.5), (13.3, 32.5), (13.3, 29.7), (16.6, 29.7)])

    # ---------------- 1 model
    image(ax, TRAIN / "t1_input.png", 27.6, 29.6, 8.8, "radiograph\n224$\\times$224")
    box(ax, 37.6, 29.6, 46.8, 38.4, "backbone\n(ImageNet init.)\nResNet-50\nDenseNet-121\nViT-B/16", lw=0.9)
    arrow(ax, [(36.4, 34.0), (37.6, 34.0)])
    image(ax, TRAIN / "t4_cam_grid_base.png", 54.8, 29.6, 8.8, "CAM $A_c$\n7$\\times$7 / 14$\\times$14")
    arrow(ax, [(46.8, 34.0), (54.8, 34.0)], label="linear head\nper cell", label_at=(50.8, 36.2))
    box(ax, 49.0, 39.8, 63.6, 43.6, "$z_c=\\mathrm{mean}_s A_{cs}$,   $p_c=\\sigma(z_c)$", edge=BLUE, lw=1.0, size=6.6)
    arrow(ax, [(59.2, 38.4), (59.2, 39.8)], colour=BLUE)

    # ---------------- 2 objective
    box(ax, 66.8, 36.6, 81.8, 43.4, "$\\mathcal{L}_{\\mathrm{cls}}$: weighted BCE\non $z_c$ and $y_c$", edge=BLUE, lw=1.1)
    box(ax, 66.8, 26.4, 81.8, 33.6, "$\\mathcal{L}_{\\mathrm{loc}}$: in-box energy\n$E=\\mathrm{softplus}(A_c)$\n"
        "$1-\\sum_s E_s U_s / \\sum_s E_s$", edge=ORANGE, lw=1.1)
    box(ax, 84.6, 36.6, 98.6, 43.4, "$\\mathcal{L}=\\mathcal{L}_{\\mathrm{cls}}+\\lambda\\,\\mathcal{L}_{\\mathrm{loc}}$\n"
        "$\\lambda=0$: control\n$\\lambda=1$: guided", lw=1.1, weight="normal")
    image(ax, TRAIN / "t5_energy_E_guided.png", 84.6, 25.4, 8.2, None)
    ax.text(93.4, 29.5, plain("$E$ and $U$\n(guided)"), fontsize=6.3, color=INK, ha="left", va="center", linespacing=1.15)
    arrow(ax, [(81.8, 40.0), (84.6, 40.0)], colour=BLUE)
    arrow(ax, [(81.8, 30.0), (83.2, 30.0), (83.2, 38.2), (84.6, 38.2)], colour=ORANGE)
    # inputs from the model
    arrow(ax, [(63.6, 41.7), (66.8, 41.7)], colour=BLUE, label="$z$", label_at=(65.2, 42.9))
    arrow(ax, [(63.6, 31.0), (66.8, 31.0)], colour=ORANGE, label="$A$", label_at=(65.2, 32.2))
    # targets from annotation, routed outside the model panel
    arrow(ax, [(24.6, 40.4), (26.0, 40.4), (26.0, 46.6), (74.3, 46.6), (74.3, 43.4)], colour=BLUE,
          label="$y$", label_at=(46.0, 46.6))
    arrow(ax, [(19.7, 26.6), (19.7, 24.4), (74.3, 24.4), (74.3, 26.4)], colour=ORANGE,
          label="$U$", label_at=(46.0, 24.4))

    # ---------------- 3 evaluation
    image(ax, TEST / "02_input_box.png", 2.1, 8.2, 9.2, "test image + box\n3,000 images\n2,053 positive pairs")
    box(ax, 14.0, 8.4, 25.0, 14.4, "trained model\nbest validation\nmacro-AUROC", lw=0.9)
    arrow(ax, [(11.3, 12.0), (14.0, 12.0)])
    arrow(ax, [(25.0, 13.0), (27.0, 13.0), (27.0, 17.8), (29.6, 17.8)], colour=BLUE)
    arrow(ax, [(25.0, 9.8), (27.0, 9.8), (27.0, 7.0), (29.6, 7.0)], colour=ORANGE)
    box(ax, 29.6, 15.2, 49.6, 20.6, "classification\nAUROC $\\cdot$ AP (macro, 14 findings)", edge=BLUE, lw=1.1)
    image(ax, TEST / "06_gradcam_guided.png", 29.6, 2.4, 9.2, None)
    image(ax, TEST / "07_occlusion_guided.png", 40.4, 2.4, 9.2, None)
    ax.text(34.2, 13.0, "Grad-CAM\n(optimized map)", fontsize=6.3, color=INK, ha="center", va="center", linespacing=1.1)
    ax.text(45.0, 13.0, "occlusion\n(independent)", fontsize=6.3, color=INK, ha="center", va="center", linespacing=1.1)
    box(ax, 53.0, 2.6, 74.4, 11.8, "localization vs. consensus box\nPointing Game $\\cdot$ EIB $\\cdot$ IoU $\\cdot$ drop-in\n"
        "references: uniform 0.039, prior 0.147", edge=ORANGE, lw=1.1)
    arrow(ax, [(49.6, 7.0), (53.0, 7.0)], colour=ORANGE)

    box(ax, 78.0, 13.6, 98.6, 20.6, "RQ1: does higher AUROC mean\nbetter localization?\nwithin-finding correlation, $\\lambda=0$",
        edge=INK, lw=1.1)
    box(ax, 78.0, 2.6, 98.6, 9.6, "RQ2: effect of $\\mathcal{L}_{\\mathrm{loc}}$\npaired $\\Delta$ ($\\lambda=1$ minus $\\lambda=0$),\n"
        "same backbone and seed", edge=INK, lw=1.1)
    arrow(ax, [(49.6, 17.9), (78.0, 17.9)], colour=BLUE)
    arrow(ax, [(49.6, 16.4), (76.2, 16.4), (76.2, 7.6), (78.0, 7.6)], colour=BLUE)
    arrow(ax, [(74.4, 9.8), (75.4, 9.8), (75.4, 15.0), (78.0, 15.0)], colour=ORANGE)
    arrow(ax, [(74.4, 5.0), (78.0, 5.0)], colour=ORANGE)

    # checkpoint link from objective to evaluation
    arrow(ax, [(99.0, 36.6), (99.0, 23.3), (19.5, 23.3), (19.5, 14.4)], colour=LINE,
          label="trained checkpoint", label_at=(58.0, 23.3))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    if CANVA:
        fig.savefig(OUT.parent / "framework_canva_import.pdf")
        print("saved", OUT.parent / "framework_canva_import.pdf")
        return
    fig.savefig(OUT.with_suffix(".pdf"))
    fig.savefig(OUT.with_suffix(".png"), dpi=220)
    with plt.rc_context({"svg.fonttype": "none"}):  # keep text editable in Inkscape/Figma
        fig.savefig(OUT.with_suffix(".svg"))
    print("saved", OUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
