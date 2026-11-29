"""
Qualitative case figure: one test image, one finding, baseline vs guided model.

Columns: input with consensus box | Grad-CAM (L_cls) | Grad-CAM (+L_loc) |
occlusion (L_cls) | occlusion (+L_loc). One row per --case. EIB in each title is read
from the evaluation records of each run, so it matches the reported tables.

    python scripts/make_case_figure.py \
        --base outputs/rerun/runs/r50_base_s42 --guided outputs/rerun/runs/r50_l1_s42 \
        --case 39077a997b195cfedd2287c9e9476b38:Cardiomegaly \
        --output docs/tex/paper/case_study.pdf
"""

import argparse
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

from src.data.dataset import CXRDataset
from src.models.factory import build_model, model_kwargs_from_config
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.xai.gradcam import GradCAM
from src.xai.occlusion import occlusion_maps

DISPLAY = 224


def load_run(run_dir, device):
    run_dir = Path(run_dir)
    config_path = run_dir / "config.yaml"
    if not (config_path.parent / "default.yaml").is_file():
        # run configs were generated next to a copy of configs/default.yaml
        config_path = PROJECT_ROOT / "outputs" / "gen_configs" / f"{run_dir.name}.yaml"
    config = load_config(config_path)
    findings = list(config["data"]["target_findings"])
    model = build_model(
        model_name=config["model"]["name"], num_classes=len(findings), pretrained=False,
        **model_kwargs_from_config(config["model"]),
    ).to(device)
    load_checkpoint(checkpoint_path=run_dir / "ckpt" / "best.pt", model=model, optimizer=None, device=device)
    model.eval()
    return config, findings, model


def record(run_dir, method, image_id, finding):
    table = pd.read_csv(Path(run_dir) / f"loc_test_{method}" / "test_localization_records.csv")
    row = table[(table.image_id == image_id) & (table.finding == finding)]
    if row.empty:
        return None
    return row.iloc[0]


def upsample(cam):
    tensor = torch.from_numpy(cam)[None, None].float()
    return F.interpolate(tensor, size=(DISPLAY, DISPLAY), mode="bilinear", align_corners=False)[0, 0].numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--guided", required=True)
    parser.add_argument("--case", action="append", required=True, help="image_id:Finding (repeatable)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--base-label", default=r"$\mathcal{L}_{\mathrm{cls}}$")
    parser.add_argument("--guided-label", default=r"$+\lambda\mathcal{L}_{\mathrm{loc}}$")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = {}
    for key, run_dir in (("base", args.base), ("guided", args.guided)):
        runs[key] = (run_dir, *load_run(run_dir, device))
    config, findings = runs["base"][1], runs["base"][2]
    external = config["data"]["external_test"]
    pre = config["preprocessing"]
    dataset = CXRDataset(
        manifest_path=external["manifest_path"], processed_root=external["processed_root"],
        findings=findings, image_size=pre["image_size"], mean=pre["mean"], std=pre["std"], load_masks=False,
    )
    index = {image_id: i for i, image_id in enumerate(dataset.manifest["image_id"].astype(str))} \
        if hasattr(dataset, "manifest") else None
    if index is None:
        manifest = pd.read_csv(external["manifest_path"], dtype={"image_id": str})
        index = {image_id: i for i, image_id in enumerate(manifest["image_id"])}
    boxes = pd.read_csv(external["annotation_csv"])

    cases = [c.split(":", 1) for c in args.case]
    fig, axes = plt.subplots(len(cases), 5, figsize=(7.2, 1.62 * len(cases) + 0.25), squeeze=False)
    titles = ["Input + box", f"Grad-CAM {args.base_label}", f"Grad-CAM {args.guided_label}",
              f"Occlusion {args.base_label}", f"Occlusion {args.guided_label}"]

    for r, (image_id, finding) in enumerate(cases):
        c = findings.index(finding)
        sample = dataset[index[image_id]]
        x = sample["image"][None].to(device)
        with Image.open(Path(external["processed_root"]) / "images" / f"{image_id}.png") as image:
            gray = np.asarray(image.convert("L").resize((DISPLAY, DISPLAY)))

        maps, eibs, probs = {}, {}, {}
        for key in ("base", "guided"):
            run_dir, cfg, _, model = runs[key]
            with GradCAM(model, cfg["model"]["name"]) as cam:
                maps[(key, "gradcam")] = upsample(cam.generate(x, class_idx=c)[0][0])
            maps[(key, "occlusion")] = upsample(occlusion_maps(model, x, c)[0])
            with torch.no_grad():
                probs[key] = torch.sigmoid(model(x)[0, c]).item()
            for method in ("gradcam", "occlusion"):
                rec = record(run_dir, method, image_id, finding)
                eibs[(key, method)] = None if rec is None else float(rec["eib"])

        panels = [None, ("base", "gradcam"), ("guided", "gradcam"), ("base", "occlusion"), ("guided", "occlusion")]
        for col, panel in enumerate(panels):
            ax = axes[r, col]
            ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
            if panel is not None:
                ax.imshow(maps[panel], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            scale = DISPLAY / 1024.0
            for b in boxes[(boxes.image_id == image_id) & (boxes.class_name == finding)].itertuples():
                ax.add_patch(patches.Rectangle(
                    (b.x_min * scale, b.y_min * scale), (b.x_max - b.x_min) * scale, (b.y_max - b.y_min) * scale,
                    fill=False, edgecolor="lime", linewidth=1.0))
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[col], fontsize=6.5)
            if panel is None:
                ax.set_ylabel(finding, fontsize=7)
                ax.text(3, DISPLAY - 6, f"p={probs['base']:.2f} / {probs['guided']:.2f}",
                        color="white", fontsize=5.5, va="bottom")
            elif eibs[panel] is not None:
                ax.text(3, DISPLAY - 6, f"EIB {eibs[panel]:.2f}", color="white", fontsize=6, va="bottom",
                        bbox=dict(facecolor="black", alpha=0.5, pad=1, linewidth=0))

    plt.subplots_adjust(left=0.04, right=0.995, top=0.9 if len(cases) == 1 else 0.94, bottom=0.01,
                        wspace=0.04, hspace=0.06)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    fig.savefig(Path(args.output).with_suffix(".png"), dpi=150)
    print("saved", args.output)


if __name__ == "__main__":
    main()
