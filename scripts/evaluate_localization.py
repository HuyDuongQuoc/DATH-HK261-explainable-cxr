import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from torch.utils.data import DataLoader

from src.data.dataset import CXRDataset
from src.data.loader import build_loader_kwargs
from src.data.protocol import (
    load_split_metadata,
    validate_checkpoint_protocol,
)
from src.metrics.localization_stats import bootstrap_macro_ci
from src.metrics.localization import DEFAULT_IOU_THRESHOLDS, iou_column, select_iou_threshold
from src.models.factory import build_model, model_kwargs_from_config
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.seed import set_seed
from src.xai.evaluation import (
    ATTRIBUTION_METHODS,
    collect_localization_records,
    summarize_by_finding,
)
from src.xai.priors import accumulate_class_priors, load_or_build_priors

CI_METRICS = ("pointing_hit", "eib", "eib_over_area", "eib_minus_prior", "iou_mean")


def build_loader(config, findings, processed_root, manifest_path):
    preprocessing = config["preprocessing"]
    dataset = CXRDataset(
        manifest_path=manifest_path,
        processed_root=processed_root,
        findings=findings,
        image_size=preprocessing["image_size"],
        mean=preprocessing["mean"],
        std=preprocessing["std"],
        load_masks=True,
    )
    kwargs = build_loader_kwargs(
        config["training"],
        pin_memory=torch.cuda.is_available(),
        batch_size=config["training"]["validation_batch_size"],
    )
    return DataLoader(dataset, shuffle=False, **kwargs)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Grad-CAM localization (Pointing Game, IoU, EIB). IoU threshold "
            "is selected on validation and then fixed for the test split."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Only evaluate about the first N images of each split (smoke test).",
    )
    parser.add_argument(
        "--method",
        choices=ATTRIBUTION_METHODS,
        default="gradcam",
        help=(
            "gradcam: last layer (equals the CAM that L_loc optimizes); "
            "gradcam_penultimate: layer3/denseblock3/second-to-last ViT block; "
            "occlusion: gradient-free, independent of the loss; "
            "chefer / rollout: ViT attention (Chefer et al. 2021 / Abnar & Zuidema 2020), "
            "the only methods for ViT-CLS (vit_b_16)."
        ),
    )
    parser.add_argument("--occlusion-patch", type=int, default=32)
    parser.add_argument("--occlusion-stride", type=int, default=32)
    parser.add_argument(
        "--box-occlusion",
        action="store_true",
        help="Measure the logit drop when hiding the whole inside/outside of the box.",
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        default=None,
        help=(
            "Fixed IoU threshold shared by all runs (recommended when comparing runs). "
            "Default: chosen on this run's validation split."
        ),
    )
    parser.add_argument(
        "--prior-cache",
        default="outputs/priors/train_union_prior.npz",
        help="Cache file for the anatomical prior (mean training union mask per finding).",
    )
    parser.add_argument("--no-prior", action="store_true")
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Skip validation (needs --iou-threshold and --split test); saves GPU time when only test numbers are needed.",
    )
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    findings = config["data"]["target_findings"]
    data_config = config["data"]

    split_metadata = load_split_metadata(Path(data_config["protocol_dir"]))
    if split_metadata.get("protocol_id") != data_config["protocol_id"]:
        raise ValueError("Configured data protocol does not match split metadata")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_name = config["model"]["name"]
    model = build_model(
        model_name=model_name,
        num_classes=len(findings),
        pretrained=False,
        **model_kwargs_from_config(config["model"]),
    ).to(device)
    checkpoint = load_checkpoint(
        checkpoint_path=args.checkpoint,
        model=model,
        optimizer=None,
        device=device,
    )
    validate_checkpoint_protocol(
        checkpoint=checkpoint,
        model_name=model_name,
        findings=findings,
        assignment_sha256=split_metadata["assignment_sha256"],
        protocol_id=data_config["protocol_id"],
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    priors = None
    if not args.no_prior:
        priors, prior_counts = load_or_build_priors(
            args.prior_cache,
            lambda: accumulate_class_priors(
                build_loader(
                    config,
                    findings,
                    Path(data_config["processed_root"]),
                    Path(data_config["train_manifest_path"]),
                ),
                len(findings),
            ),
            findings,
        )

    record_kwargs = {
        "method": args.method,
        "priors": priors,
        "box_occlusion": args.box_occlusion,
        "occlusion_kwargs": {
            "patch": args.occlusion_patch,
            "stride": args.occlusion_stride,
        },
        "max_images": args.max_images,
    }

    if args.test_only and (args.iou_threshold is None or args.split != "test"):
        raise ValueError("--test-only requires --iou-threshold and --split test")

    # 1) Validation: choose the IoU threshold (skipped with --test-only)
    selected_threshold, mean_iou_by_threshold = None, None
    splits = {}
    if not args.test_only:
        val_loader = build_loader(
            config,
            findings,
            Path(data_config["processed_root"]),
            Path(data_config["val_manifest_path"]),
        )
        val_records = collect_localization_records(
            model, model_name, val_loader, findings, device, **record_kwargs,
        )
        if val_records.empty:
            raise ValueError("No valid (image, class) pairs in validation")
        selected_threshold, mean_iou_by_threshold = select_iou_threshold(val_records)
        splits["val"] = (val_records, "validation")
    if args.iou_threshold is not None:
        threshold = float(args.iou_threshold)
        threshold_source = "fixed (--iou-threshold)"
        if threshold not in [float(t) for t in DEFAULT_IOU_THRESHOLDS]:
            raise ValueError("--iou-threshold must be one of DEFAULT_IOU_THRESHOLDS")
    else:
        threshold = selected_threshold
        threshold_source = "validation"
    print(f"IoU threshold ({threshold_source}): {threshold:.2f}", flush=True)

    result = {
        "model": model_name,
        "checkpoint": str(args.checkpoint),
        "iou_threshold": threshold,
        "iou_threshold_selected_on": threshold_source,
        "iou_threshold_best_on_validation": selected_threshold,
        "method": args.method,
        "occlusion": record_kwargs["occlusion_kwargs"] if args.method == "occlusion" else None,
        "box_occlusion": args.box_occlusion,
        "prior": None if priors is None else str(args.prior_cache),
        "validation_mean_iou_by_threshold": mean_iou_by_threshold,
        "max_images": args.max_images,
        "test_only": args.test_only,
    }

    # 2) Test: use the fixed threshold
    if args.split == "test":
        external = data_config["external_test"]
        test_loader = build_loader(
            config,
            findings,
            Path(external["processed_root"]),
            Path(external["manifest_path"]),
        )
        test_records = collect_localization_records(
            model, model_name, test_loader, findings, device, **record_kwargs,
        )
        splits["test"] = (test_records, "external_test")

    for split_name, (records, label) in splits.items():
        table = summarize_by_finding(records, findings, threshold)
        records.to_csv(output_dir / f"{split_name}_localization_records.csv", index=False)
        table.to_csv(output_dir / f"{split_name}_localization_by_finding.csv", index=False)
        macro = table[table["finding"] == "MACRO"].iloc[0]
        result[split_name] = {
            "split": label,
            "n_pairs": int(macro["n_pairs"]),
            "macro_pointing_hit_rate": float(macro["pointing_hit_rate"]),
            "macro_eib": float(macro["eib"]),
            "macro_iou": float(macro["iou"]),
            "iou_column": iou_column(threshold),
            "macro": {
                key: float(value)
                for key, value in macro.items()
                if key not in ("finding", "n_pairs")
            },
            "bootstrap_ci_by_image": {
                metric: bootstrap_macro_ci(records, metric, n_boot=args.n_boot)
                for metric in CI_METRICS
                if metric in records.columns and args.n_boot > 0
            },
        }
        print(split_name, result[split_name], flush=True)

    (output_dir / "localization_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
