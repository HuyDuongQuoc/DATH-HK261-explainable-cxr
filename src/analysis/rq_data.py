"""
Load run results into a long run x finding table for the RQ1/RQ2 analysis.
Does not import matplotlib.

Expected run layout:
    <run>/res/config.json, res/best_val_metrics.json
    <run>/cls_test/test_metrics.json
    <run>/loc/                 Grad-CAM on validation
    <run>/loc_test_gradcam/    Grad-CAM on test, with prior/box_area
    <run>/loc_test_occlusion/  occlusion + box occlusion on test
    <run>/loc_test/            legacy layout (Grad-CAM without prior)
"""

import json
import re
from pathlib import Path

import pandas as pd

ARCH_LABELS = {
    "resnet50": "ResNet-50",
    "resnet50_dilated": "ResNet-50 (dilated)",
    "densenet121": "DenseNet-121",
    "vit_b_16_gap": "ViT-B/16 (GAP)",
    "vit_b_16": "ViT-B/16 (CLS)",
}

BASELINE_VARIANT = "baseline"

LOC_FOLDERS = {
    ("test", "gradcam"): ["loc_test_gradcam", "loc_test"],
    ("test", "occlusion"): ["loc_test_occlusion"],
    ("test", "chefer"): ["loc_test_chefer"],
    ("test", "rollout"): ["loc_test_rollout"],
    ("val", "gradcam"): ["loc"],
}

SEED_PATTERN = re.compile(r"_s(\d+)$")


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_info(run_dir, source=None):
    """
    Model, lambda (0 when L_loc is off), L_loc variant, seed, source and loss of a run,
    read from its saved config.

    model: the model name, with "_dilated" appended for a ResNet-50 with a dilated
        layer4 (14x14 CAM), so dilated runs are only paired with dilated runs.
    variant: "<mask>-<activation>" of L_loc (union-softplus is the paper default);
        "baseline" when L_loc is off.
    source: where the run was trained (e.g. "modal", "local"). Pairs never mix
        sources. Taken from the argument, else config["run_source"], else "default".
    """
    run_dir = Path(run_dir)
    config = _read_json(run_dir / "res" / "config.json") or _read_json(run_dir / "config.json")
    if config is None:
        return None
    loc = config.get("localization_loss", {})
    lam = float(loc.get("lambda_loc", 0.0)) if loc.get("enabled") else 0.0
    variant = (
        f"{loc.get('mask', 'union')}-{loc.get('activation', 'softplus')}" if lam > 0
        else BASELINE_VARIANT
    )
    seed = config.get("seed")
    if seed is None:
        match = SEED_PATTERN.search(run_dir.name)
        seed = int(match.group(1)) if match else None
    model = config["model"]["name"]
    dilated = bool(config["model"].get("dilate_last_stage", False))
    if dilated:
        model = f"{model}_dilated"
    return {
        "run": run_dir.name,
        "model": model,
        "arch": ARCH_LABELS.get(model, model),
        "lambda": lam,
        "variant": variant,
        "dilated": dilated,
        "seed": seed,
        "source": source or config.get("run_source") or "default",
        "loss": json.dumps(config.get("training", {}).get("loss", {}), sort_keys=True),
    }


def classification_by_finding(run_dir, split="test"):
    run_dir = Path(run_dir)
    if split == "test":
        metrics = _read_json(run_dir / "cls_test" / "test_metrics.json")
    else:
        metrics = _read_json(run_dir / "res" / "best_val_metrics.json") or _read_json(
            run_dir / "best_val_metrics.json"
        )
    if not metrics:
        return None
    rows = metrics["per_class"]
    frame = pd.DataFrame(rows) if isinstance(rows, list) else pd.DataFrame(
        [{"finding": k, **v} for k, v in rows.items()]
    )
    return frame[["finding", "auroc", "average_precision"]].rename(
        columns={"average_precision": "auprc"}
    )


def localization_folder(run_dir, split="test", method="gradcam"):
    for folder in LOC_FOLDERS[(split, method)]:
        path = Path(run_dir) / folder
        if (path / f"{split}_localization_by_finding.csv").is_file():
            return path
    return None


def localization_by_finding(run_dir, split="test", method="gradcam"):
    folder = localization_folder(run_dir, split, method)
    if folder is None:
        return None
    table = pd.read_csv(folder / f"{split}_localization_by_finding.csv")
    return table[table["finding"] != "MACRO"].copy()


def localization_records(run_dir, split="test", method="gradcam"):
    folder = localization_folder(run_dir, split, method)
    if folder is None:
        return None
    path = folder / f"{split}_localization_records.csv"
    return pd.read_csv(path) if path.is_file() else None


def predictions_path(run_dir, split="test"):
    run_dir = Path(run_dir)
    candidates = (
        [run_dir / "cls_test" / "test_predictions.csv"]
        if split == "test"
        else [run_dir / "res" / "best_val_predictions.csv", run_dir / "best_val_predictions.csv"]
    )
    return next((p for p in candidates if p.is_file()), None)


def parse_root(spec):
    """"label=path" -> (path, label); a bare path has no label."""
    if "=" in spec and not Path(spec).exists():
        label, path = spec.split("=", 1)
        return path, label
    return spec, None


def collect_runs(roots, pattern="*"):
    """
    Runs found in one or more roots. Each root may be "label=path"; the label becomes
    the run's source, so runs from different roots (e.g. Modal vs local GPU) are never paired.
    """
    if isinstance(roots, (str, Path)):
        roots = [roots]
    infos = []
    for spec in roots:
        root, label = parse_root(str(spec))
        for run_dir in sorted(Path(root).glob(pattern)):
            if run_dir.is_dir():
                info = run_info(run_dir, source=label)
                if info is not None:
                    info["path"] = str(run_dir)
                    infos.append(info)
    runs = pd.DataFrame(infos)
    if not runs.empty and runs.duplicated(["source", "run"]).any():
        raise ValueError("Duplicate run names within one source")
    return runs


def long_table(runs, split="test", method="gradcam"):
    """Run x finding table of classification and localization metrics (skips incomplete runs)."""
    frames, missing = [], []
    for info in runs.to_dict("records"):
        cls = classification_by_finding(info["path"], split)
        loc = localization_by_finding(info["path"], split, method)
        if cls is None or loc is None:
            missing.append(info["run"])
            continue
        merged = cls.merge(loc, on="finding", how="inner")
        for key in ("run", "model", "arch", "lambda", "variant", "seed", "source"):
            merged[key] = info.get(key)
        frames.append(merged)
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return table, missing


def markdown_table(frame, index=True, digits=4):
    """Simple Markdown table (no tabulate dependency)."""
    frame = frame.round(digits)
    if index:
        frame = frame.reset_index()
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    rule = "|" + "|".join("---" for _ in frame.columns) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])
