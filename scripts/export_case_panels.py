"""
Export one case as separate square panels (no titles), one per pipeline stage, for
assembling the framework diagram.

    python scripts/export_case_panels.py \
        --base outputs/rerun/runs/r50_base_s42 --guided outputs/rerun/runs/r50_l1_s42 \
        --image-id ff9fcc4087ed5e941209aa3fa948e364 --finding "Aortic enlargement" \
        --output-dir docs/tex/figures/case_aortic

Panels (PNG + PDF each; *_base / *_guided for model-dependent stages):
    01_input                 radiograph as fed to the model (224x224)
    02_input_box             + consensus box
    03_mask_U                union mask U used by L_loc and by the metrics
    04_cam_A_{base,guided}   class activation map A on the native 7x7 grid (diverging, 0 = white)
    05_energy_E_{...}        E = softplus(A) resized to 224 over the image, with the box
    06_gradcam_{...}         test-time Grad-CAM overlay with the box
    07_occlusion_{...}       test-time occlusion overlay with the box
values.json records p, EIB (from the evaluation records) and the in-box energy ratio of E.
"""

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.make_case_figure import DISPLAY, load_run, record, upsample
from src.data.dataset import CXRDataset
from src.losses.localization_loss import positive_part
from src.models.resnet import forward_with_activation
from src.xai.gradcam import GradCAM
from src.xai.occlusion import occlusion_maps


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300 if ext == "png" else None, pad_inches=0)
    plt.close(fig)


def panel():
    fig = plt.figure(figsize=(2, 2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return fig, ax


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--guided", required=True)
    parser.add_argument("--image-id", required=True)
    parser.add_argument("--finding", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {k: (d, *load_run(d, device)) for k, d in (("base", args.base), ("guided", args.guided))}
    config, findings = runs["base"][1], runs["base"][2]
    c = findings.index(args.finding)
    ext = config["data"]["external_test"]
    pre = config["preprocessing"]
    dataset = CXRDataset(manifest_path=ext["manifest_path"], processed_root=ext["processed_root"],
                         findings=findings, image_size=pre["image_size"], mean=pre["mean"], std=pre["std"],
                         load_masks=True)
    manifest = pd.read_csv(ext["manifest_path"], dtype={"image_id": str})
    sample = dataset[int(np.flatnonzero(manifest["image_id"].eq(args.image_id))[0])]
    x = sample["image"][None].to(device)
    mask = sample["union_masks"][c].numpy() if "union_masks" in sample else None
    with Image.open(Path(ext["processed_root"]) / "images" / f"{args.image_id}.png") as image:
        gray = np.asarray(image.convert("L").resize((DISPLAY, DISPLAY)))
    boxes = pd.read_csv(ext["annotation_csv"])
    boxes = boxes[(boxes.image_id == args.image_id) & (boxes.class_name == args.finding)]
    scale = DISPLAY / 1024.0

    def draw_box(ax, color="lime", lw=2.0):
        for b in boxes.itertuples():
            ax.add_patch(patches.Rectangle((b.x_min * scale, b.y_min * scale), (b.x_max - b.x_min) * scale,
                                           (b.y_max - b.y_min) * scale, fill=False, edgecolor=color, linewidth=lw))

    def overlay(name, heat, cmap="jet", alpha=0.45, vmin=0, vmax=1):
        fig, ax = panel()
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
        ax.imshow(heat, cmap=cmap, alpha=alpha, vmin=vmin, vmax=vmax)
        draw_box(ax)
        save(fig, out, name)

    fig, ax = panel(); ax.imshow(gray, cmap="gray", vmin=0, vmax=255); save(fig, out, "01_input")
    fig, ax = panel(); ax.imshow(gray, cmap="gray", vmin=0, vmax=255); draw_box(ax); save(fig, out, "02_input_box")
    if mask is not None:
        fig, ax = panel(); ax.imshow(mask, cmap="gray", vmin=0, vmax=1); save(fig, out, "03_mask_U")

    values = {"image_id": args.image_id, "finding": args.finding}
    for key in ("base", "guided"):
        run_dir, cfg, _, model = runs[key]
        with torch.no_grad():
            logits, activation = forward_with_activation(model, cfg["model"]["name"], x)
        cam = activation[0, c].float().cpu().numpy()
        lim = float(np.abs(cam).max())
        fig, ax = panel()
        ax.imshow(cam, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
        save(fig, out, f"04_cam_A_{key}")

        energy = positive_part(activation[:, c:c + 1], "softplus")
        energy = F.interpolate(energy, size=(DISPLAY, DISPLAY), mode="bilinear", align_corners=False)[0, 0]
        energy = energy.cpu().numpy()
        overlay(f"05_energy_E_{key}", energy / energy.max())

        with GradCAM(model, cfg["model"]["name"]) as gc:
            overlay(f"06_gradcam_{key}", upsample(gc.generate(x, class_idx=c)[0][0]))
        overlay(f"07_occlusion_{key}", upsample(occlusion_maps(model, x, c)[0]))

        values[key] = {
            "run": str(run_dir),
            "probability": float(torch.sigmoid(logits[0, c])),
            "logit": float(logits[0, c]),
            "in_box_energy_ratio_E": None if mask is None else float((energy * mask).sum() / energy.sum()),
            "eib_gradcam": float(record(run_dir, "gradcam", args.image_id, args.finding)["eib"]),
            "eib_occlusion": float(record(run_dir, "occlusion", args.image_id, args.finding)["eib"]),
        }
    (out / "values.json").write_text(json.dumps(values, indent=2))
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
