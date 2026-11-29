"""
Export the TRAINING side of the framework figure from one training image: the three
readers' boxes, the targets built from them, and the CAM / energy that L_loc acts on.

    python scripts/export_train_panels.py \
        --base outputs/rerun/runs/r50_base_s42 --guided outputs/rerun/runs/r50_l1_s42 \
        --image-id 442c07cd30e5e5acb538377be3dd4051 --finding "Aortic enlargement" \
        --output-dir docs/tex/figures/case_train

Panels (PNG + PDF):
    t1_input                     training radiograph (224x224)
    t2_readers                   boxes of the three readers (one colour each)
    t3_union_U / t3_soft_S       union target U and soft target S (fraction of readers)
    t4_cam_grid_{base,guided}    CAM A on the 7x7 grid drawn over the image, with U outline
    t5_energy_E_{base,guided}    E = softplus(A) at mask resolution, with U outline
values.json: in-box energy ratio sum(E*U)/sum(E), i.e. 1 - L_loc for this pair.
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

from scripts.export_case_panels import panel, save
from scripts.make_case_figure import DISPLAY, load_run
from src.data.dataset import CXRDataset
from src.losses.localization_loss import positive_part
from src.models.resnet import forward_with_activation

READER_COLOURS = ["#ff3b30", "#34c759", "#0ab5ff"]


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
    data, pre = config["data"], config["preprocessing"]
    manifest_path = data["train_manifest_path"]
    dataset = CXRDataset(manifest_path=manifest_path, processed_root=data["processed_root"], findings=findings,
                         image_size=pre["image_size"], mean=pre["mean"], std=pre["std"], load_masks=True)
    manifest = pd.read_csv(manifest_path, dtype={"image_id": str})
    hits = np.flatnonzero(manifest["image_id"].eq(args.image_id))
    if len(hits) != 1:
        raise SystemExit("image is not in the training split")
    sample = dataset[int(hits[0])]
    x = sample["image"][None].to(device)
    union = sample["union_masks"][c].numpy()
    soft = sample["soft_masks"][c].numpy()

    with Image.open(Path(data["processed_root"]) / "images" / f"{args.image_id}.png") as image:
        gray = np.asarray(image.convert("L").resize((DISPLAY, DISPLAY)))
    boxes = pd.read_csv(data["annotation_csv"])
    boxes = boxes[(boxes.image_id == args.image_id) & (boxes.class_name == args.finding)]
    raw_w = float(boxes["raw_width"].iloc[0] * boxes["scale_x"].iloc[0]) if "scale_x" in boxes else 1024.0
    scale = DISPLAY / raw_w

    def base_image(ax):
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)

    def outline_u(ax):
        ax.contour(union, levels=[0.5], colors="white", linewidths=1.4, linestyles="--")

    fig, ax = panel(); base_image(ax); save(fig, out, "t1_input")
    fig, ax = panel(); base_image(ax)
    for (reader, rows), colour in zip(boxes.groupby("rad_id"), READER_COLOURS):
        for b in rows.itertuples():
            ax.add_patch(patches.Rectangle((b.x_min * scale, b.y_min * scale), (b.x_max - b.x_min) * scale,
                                           (b.y_max - b.y_min) * scale, fill=False, edgecolor=colour, linewidth=2))
    save(fig, out, "t2_readers")
    fig, ax = panel(); ax.imshow(union, cmap="gray", vmin=0, vmax=1); save(fig, out, "t3_union_U")
    fig, ax = panel(); ax.imshow(soft, cmap="gray", vmin=0, vmax=1); save(fig, out, "t3_soft_S")

    values = {"image_id": args.image_id, "finding": args.finding, "split": "train",
              "readers": int(boxes["rad_id"].nunique())}
    for key in ("base", "guided"):
        run_dir, cfg, _, model = runs[key]
        with torch.no_grad():
            logits, activation = forward_with_activation(model, cfg["model"]["name"], x)
        cam = activation[0, c].float().cpu().numpy()
        n = cam.shape[0]
        lim = float(np.abs(cam).max())
        fig, ax = panel(); base_image(ax)
        ax.imshow(cam, cmap="RdBu_r", vmin=-lim, vmax=lim, alpha=0.55, interpolation="nearest",
                  extent=(0, DISPLAY, DISPLAY, 0))
        for k in range(1, n):
            ax.axhline(k * DISPLAY / n, color="black", linewidth=0.4, alpha=0.6)
            ax.axvline(k * DISPLAY / n, color="black", linewidth=0.4, alpha=0.6)
        outline_u(ax)
        save(fig, out, f"t4_cam_grid_{key}")

        energy = positive_part(activation[:, c:c + 1], "softplus")
        energy = F.interpolate(energy, size=union.shape, mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        fig, ax = panel(); base_image(ax)
        ax.imshow(energy / energy.max(), cmap="jet", alpha=0.45, vmin=0, vmax=1)
        outline_u(ax)
        save(fig, out, f"t5_energy_E_{key}")
        values[key] = {"run": str(run_dir), "probability": float(torch.sigmoid(logits[0, c])),
                       "in_box_energy_ratio": float((energy * union).sum() / energy.sum()),
                       "L_loc": float(1 - (energy * union).sum() / energy.sum())}
    (out / "values.json").write_text(json.dumps(values, indent=2))
    print(json.dumps(values, indent=2))


if __name__ == "__main__":
    main()
