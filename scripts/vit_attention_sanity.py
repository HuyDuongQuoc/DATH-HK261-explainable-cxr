"""
Sanity checks for the ViT attention explanations (G2b) on a few external-test images.

    venv/bin/python scripts/vit_attention_sanity.py \
        --config configs/ext/vit_cls_base_s42.yaml \
        --checkpoint outputs/kaggle_bundle/runs/vit_ft_base_s42/ckpt/best.pt \
        --name vit_cls_base_s42 --output-dir outputs/ext/figures

Writes to --output-dir:
    <name>_heatmaps.png       image, box and the Chefer / Rollout maps (+ Grad-CAM for ViT-GAP)
    <name>_sanity.json        per method: share of empty maps, min/mean raw energy
    <name>_token_norms.json   distribution of patch-token norms before the final LayerNorm
                              (high-norm "artifact" tokens, Darcet et al., ICLR 2024)
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import CXRDataset  # noqa: E402
from src.metrics.localization import energy_inside_box, resize_heatmap  # noqa: E402
from src.models.factory import build_model  # noqa: E402
from src.utils.checkpoint import load_checkpoint  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.xai.attention import AttentionExplainer, patch_token_norms  # noqa: E402
from src.xai.gradcam import GradCAM  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output-dir", default="outputs/ext/figures")
    parser.add_argument("--n-examples", type=int, default=6)
    parser.add_argument("--n-norm-images", type=int, default=256)
    args = parser.parse_args()

    config = load_config(args.config)
    findings = config["data"]["target_findings"]
    model_name = config["model"]["name"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(model_name, len(findings), pretrained=False).to(device).eval()
    load_checkpoint(args.checkpoint, model, device=device)

    pre = config["preprocessing"]
    external = config["data"]["external_test"]
    dataset = CXRDataset(external["manifest_path"], external["processed_root"], findings,
                         pre["image_size"], pre["mean"], pre["std"], load_masks=True)

    # (image index, class) pairs with a box, spread over findings
    pairs, used = [], set()
    for index in range(len(dataset)):
        item = dataset[index]
        for c in item["mask_valid"].nonzero().flatten().tolist():
            if c not in used:
                pairs.append((index, c))
                used.add(c)
                break
        if len(pairs) >= args.n_examples:
            break

    methods = {"chefer": AttentionExplainer(model, model_name, "chefer"),
               "rollout": AttentionExplainer(model, model_name, "rollout")}
    if model_name == "vit_b_16_gap":
        methods["gradcam"] = GradCAM(model, model_name)

    sanity = {m: {"n": 0, "empty": 0, "raw_energy_min": float("inf"), "raw_energy_mean": 0.0, "eib": []}
              for m in methods}
    panels = []
    for index, c in pairs:
        item = dataset[index]
        image = item["image"][None].to(device)
        mask = item["union_masks"][c].numpy()
        row = {"image": item["image"][0].numpy(), "mask": mask, "finding": findings[c], "maps": {}}
        for name, method in methods.items():
            if name == "gradcam":
                maps, _ = method.generate(image, c)
                raw = maps
            else:
                raw_t, _ = method.raw(image, c)
                raw = raw_t.cpu().numpy()
                maps, _ = method.generate(image, c)
            heat = resize_heatmap(maps[0], mask.shape[0])
            s = sanity[name]
            s["n"] += 1
            s["empty"] += int(maps[0].max() <= 0)
            energy = float(np.clip(raw, 0, None).sum())
            s["raw_energy_min"] = min(s["raw_energy_min"], energy)
            s["raw_energy_mean"] += energy / len(pairs)
            s["eib"].append(float(energy_inside_box(heat, mask)))
            row["maps"][name] = heat
        panels.append(row)
    if "gradcam" in methods:
        methods["gradcam"].remove()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}_sanity.json").write_text(json.dumps(sanity, indent=2), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cols = 1 + len(methods)
    fig, axes = plt.subplots(len(panels), cols, figsize=(2.2 * cols, 2.2 * len(panels)))
    axes = np.atleast_2d(axes)
    for r, row in enumerate(panels):
        axes[r, 0].imshow(row["image"], cmap="gray")
        axes[r, 0].contour(row["mask"], levels=[0.5], colors="lime", linewidths=0.8)
        axes[r, 0].set_title(row["finding"], fontsize=7)
        for k, name in enumerate(methods, start=1):
            axes[r, k].imshow(row["image"], cmap="gray")
            axes[r, k].imshow(row["maps"][name], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            axes[r, k].contour(row["mask"], levels=[0.5], colors="lime", linewidths=0.8)
            if r == 0:
                axes[r, k].set_title(name, fontsize=8)
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{args.name}_heatmaps.png", dpi=120)
    plt.close(fig)

    # patch-token norms
    norms = []
    with torch.no_grad():
        for start in range(0, min(args.n_norm_images, len(dataset)), 32):
            batch = torch.stack([dataset[i]["image"] for i in range(start, min(start + 32, args.n_norm_images))])
            norms.append(patch_token_norms(model, model_name, batch.to(device)).cpu().numpy())
    norms = np.concatenate(norms).reshape(-1)
    q1, med, q3 = np.percentile(norms, [25, 50, 75])
    threshold = q3 + 3 * (q3 - q1)
    per_image = (np.concatenate([n.reshape(len(n), -1) for n in [norms.reshape(-1, 196)]]) > threshold).sum(1)
    summary = {
        "n_images": int(len(norms) // 196),
        "quantiles": {str(q): float(np.percentile(norms, q)) for q in (1, 5, 25, 50, 75, 95, 99, 99.9)},
        "max": float(norms.max()),
        "outlier_threshold_q3_plus_3iqr": float(threshold),
        "outlier_token_fraction": float((norms > threshold).mean()),
        "images_with_outlier_tokens": float((per_image > 0).mean()),
        "mean_outlier_tokens_per_image": float(per_image.mean()),
        "max_over_median": float(norms.max() / med),
    }
    (out / f"{args.name}_token_norms.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"sanity": {k: {kk: vv for kk, vv in v.items() if kk != "eib"} for k, v in sanity.items()},
                      "token_norms": summary}, indent=2))


if __name__ == "__main__":
    main()
