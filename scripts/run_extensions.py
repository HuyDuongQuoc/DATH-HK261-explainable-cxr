"""
Resumable queue for the extension experiments (docs/experiments/extension-plan.md).

    venv/bin/python scripts/run_extensions.py --groups G2b,G1a,G1b,G1c,G2a
    venv/bin/python scripts/run_extensions.py --list            # jobs and their state
    venv/bin/python scripts/run_extensions.py --select-lambda   # G2a: choose λ on validation

Each job runs its steps in order; a step whose output already exists is skipped, so
the queue can be stopped and restarted at any time (training resumes from last.pt):

    train              scripts/train.py                       -> res/train_done.json
    cls_test           scripts/evaluate.py --split test       -> cls_test/test_metrics.json
    loc_val_gradcam    evaluate_localization --split val      -> loc/localization_summary.json
                       (IoU threshold and λ selection use validation only)
    loc_test_gradcam   Grad-CAM, test only, IoU 0.30, prior   -> loc_test_gradcam/...
    loc_test_occlusion occlusion + box occlusion, test only   -> loc_test_occlusion/...
    loc_test_chefer / loc_test_rollout (G2b, ViT only)

Configs are generated into configs/ext/ (one file per run; configs/ext/default.yaml
is configs/default.yaml with the local data paths). The six paper configs are not
changed. Runs go to outputs/ext/runs/<run>/ (G2b: outputs/ext/vit_xai/<run>/), logs
to outputs/ext/logs/<run>.log, and every step is recorded in outputs/ext/status.csv.
Only ckpt/best.pt is kept once training has finished.

The external test set is never used to select λ, checkpoints or thresholds: test
steps only read the checkpoint chosen on validation and the fixed IoU threshold 0.30.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import merge_dict  # noqa: E402

PYTHON = sys.executable
CONFIG_DIR = PROJECT_ROOT / "configs" / "ext"
EXT_ROOT = PROJECT_ROOT / "outputs" / "ext"
BUNDLE = PROJECT_ROOT / "outputs" / "kaggle_bundle"
PRIOR_CACHE = BUNDLE / "priors" / "train_union_prior.npz"
COMMON_IOU_THRESHOLD = "0.30"
RUN_SOURCE = "local-rtx3060"

# Local overrides of configs/default.yaml: preprocessed data of the protocol (the same
# images/masks and byte-identical manifests used for the Modal runs) and loader workers.
LOCAL_DEFAULTS = {
    "run_source": RUN_SOURCE,
    "data": {
        "processed_root": "outputs/kaggle_bundle/data/trainval",
        "external_test": {"processed_root": "outputs/kaggle_bundle/data/test"},
    },
    "training": {"num_workers": 4, "show_progress": False},
}

ARCH_CONFIGS = {
    "r50": ("resnet50_baseline.yaml", "resnet50_location.yaml"),
    "d121": ("densenet121_baseline.yaml", "densenet121_location.yaml"),
    "vit_gap": ("vit_gap_baseline.yaml", "vit_gap_location.yaml"),
    "r50dil": ("resnet50_baseline.yaml", "resnet50_location.yaml"),
}

TRAIN_STEPS = ("train", "cls_test", "loc_val_gradcam", "loc_test_gradcam", "loc_test_occlusion")
STEP_OUTPUT = {
    "train": "res/train_done.json",
    "cls_test": "cls_test/test_metrics.json",
    "loc_val_gradcam": "loc/localization_summary.json",
    "loc_test_gradcam": "loc_test_gradcam/localization_summary.json",
    "loc_test_occlusion": "loc_test_occlusion/localization_summary.json",
    "loc_test_chefer": "loc_test_chefer/localization_summary.json",
    "loc_test_rollout": "loc_test_rollout/localization_summary.json",
}
LAMBDA_TAGS = {0.25: "l025", 0.5: "l05", 1.0: "l1", 2.0: "l2", 5.0: "l5", 10.0: "l10"}


@dataclass
class Job:
    name: str
    group: str
    config: dict  # overrides merged onto the arch config
    arch_file: str
    steps: tuple
    run_root: Path = EXT_ROOT / "runs"
    checkpoint: Path = None  # G2b: existing checkpoint, no training
    saved_config: Path = None
    notes: list = field(default_factory=list)

    @property
    def run_dir(self):
        return self.run_root / self.name

    @property
    def config_path(self):
        return CONFIG_DIR / f"{self.name}.yaml"

    @property
    def best_checkpoint(self):
        return self.checkpoint or self.run_dir / "ckpt" / "best.pt"


def train_job(group, arch, seed, lam=0.0, mask="union", activation="softplus", tag=None):
    base_file, loc_file = ARCH_CONFIGS[arch]
    overrides = {"seed": seed}
    if lam > 0:
        overrides["localization_loss"] = {
            "enabled": True, "lambda_loc": float(lam), "mask": mask, "activation": activation,
        }
    else:
        overrides["localization_loss"] = {"enabled": False}
    if arch == "r50dil":
        overrides["model"] = {"dilate_last_stage": True}
    if tag is None:
        tag = "base" if lam == 0 else LAMBDA_TAGS[float(lam)]
        if lam > 0 and (mask, activation) != ("union", "softplus"):
            tag += f"_{mask if mask != 'union' else activation}"
    steps = TRAIN_STEPS
    if group == "G2a":
        steps = ("train", "loc_val_gradcam")  # test only for the λ selected on validation
    return Job(f"{arch}_{tag}_s{seed}", group, overrides, loc_file if lam > 0 else base_file, steps)


def build_jobs():
    jobs = []
    # G2b: ViT-specific explanations on existing checkpoints (no training)
    for seed in (42, 43):
        for kind, source, model, arch_file in (
            ("vit_cls", f"vit_ft_base_s{seed}", "vit_b_16", "vit_gap_baseline.yaml"),
            ("vit_gap", f"vit_gap_ft_base_s{seed}", "vit_b_16_gap", "vit_gap_baseline.yaml"),
        ):
            steps = ("cls_test", "loc_test_chefer", "loc_test_rollout", "loc_test_gradcam", "loc_test_occlusion")
            if kind == "vit_cls":
                steps = ("cls_test", "loc_test_chefer", "loc_test_rollout", "loc_test_occlusion")
            jobs.append(Job(
                f"{kind}_base_s{seed}", "G2b",
                {"seed": seed, "model": {"name": model}, "localization_loss": {"enabled": False}},
                arch_file, steps, run_root=EXT_ROOT / "vit_xai",
                checkpoint=BUNDLE / "runs" / source / "ckpt" / "best.pt",
                saved_config=BUNDLE / "runs" / source / "res" / "config.json",
            ))
    # G1a: more seeds, seed 44 for every arch first, then 45, then 46
    for seed in (44, 45, 46):
        for arch in ("r50", "d121", "vit_gap"):
            jobs += [train_job("G1a", arch, seed), train_job("G1a", arch, seed, 1.0)]
    # G1b: L_loc mask / activation ablation (baseline and union-softplus come from G1a)
    for seed in (44, 45):
        for arch in ("r50", "d121"):
            jobs += [
                train_job("G1b", arch, seed, 1.0, mask="majority"),
                train_job("G1b", arch, seed, 1.0, mask="soft"),
                train_job("G1b", arch, seed, 1.0, activation="relu"),
            ]
    # G1c: dilated ResNet-50 (14x14 CAM)
    for seed in (44, 45, 46):
        jobs += [train_job("G1c", "r50dil", seed), train_job("G1c", "r50dil", seed, 1.0)]
    # G2a: λ grid for ResNet-50 (λ = 0 and 1 come from G1a)
    for seed in (44, 45):
        for lam in (0.25, 0.5, 2.0, 5.0, 10.0):
            jobs.append(train_job("G2a", "r50", seed, lam))
    return jobs


# ---------------------------------------------------------------- configs

def local_default_config():
    default = yaml.safe_load((PROJECT_ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))
    return merge_dict(default, LOCAL_DEFAULTS)


def recipe_overrides():
    """Recipe changes applied after a failure (e.g. OOM -> batch 8 for both arms), see outputs/ext/recipe_changes.json."""
    path = EXT_ROOT / "recipe_changes.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def job_config(job, smoke=None):
    arch = yaml.safe_load((PROJECT_ROOT / "configs" / job.arch_file).read_text(encoding="utf-8")) or {}
    config = merge_dict(arch, job.config)
    change = recipe_overrides().get(job.group)
    if change:
        config = merge_dict(config, change["overrides"])
    if smoke:
        config = merge_dict(config, {"training": {"epochs": smoke["epochs"]}})
    return config


def write_configs(jobs, config_dir=CONFIG_DIR, smoke=None):
    config_dir.mkdir(parents=True, exist_ok=True)
    header = "# Generated by scripts/run_extensions.py; do not edit by hand.\n"
    (config_dir / "default.yaml").write_text(
        header + yaml.safe_dump(local_default_config(), sort_keys=False), encoding="utf-8")
    for job in jobs:
        path = config_dir / f"{job.name}.yaml"
        path.write_text(header + yaml.safe_dump(job_config(job, smoke), sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------- running

def step_done(job, step):
    return (job.run_dir / STEP_OUTPUT[step]).is_file()


def step_command(job, step, config_path, eval_args):
    run = job.run_dir
    ckpt = str(job.best_checkpoint)
    if step == "train":
        cmd = [PYTHON, "scripts/train.py", "--config", str(config_path),
               "--checkpoint-dir", str(run / "ckpt"), "--result-dir", str(run / "res")]
        last = run / "ckpt" / "last.pt"
        if last.is_file():
            cmd += ["--resume", str(last)]
        return cmd
    if step == "cls_test":
        return [PYTHON, "scripts/evaluate.py", "--config", str(config_path), "--checkpoint", ckpt,
                "--output-dir", str(run / "cls_test"), "--split", "test"]
    loc = [PYTHON, "scripts/evaluate_localization.py", "--config", str(config_path),
           "--checkpoint", ckpt, "--prior-cache", str(PRIOR_CACHE)]
    if step == "loc_val_gradcam":
        return loc + ["--output-dir", str(run / "loc"), "--split", "val", "--method", "gradcam"] + eval_args
    method = step.removeprefix("loc_test_")
    extra = ["--box-occlusion"] if method == "occlusion" else []
    return loc + ["--output-dir", str(run / step), "--split", "test", "--test-only",
                  "--iou-threshold", COMMON_IOU_THRESHOLD, "--method", method, *extra] + eval_args


def append_status(row, path=EXT_ROOT / "status.csv"):
    new = not path.is_file()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def finish_training(job, seconds):
    """Write the done marker (with a few sanity checks) and keep only best.pt."""
    import pandas as pd

    res = job.run_dir / "res"
    history = pd.read_csv(res / "history.csv")
    best = json.loads((res / "best_val_metrics.json").read_text(encoding="utf-8"))
    numeric = history.select_dtypes("number")
    info = {
        "epochs_run": int(len(history)),
        "checkpoint_epoch": best.get("checkpoint_epoch"),
        "val_macro_auroc": best.get("macro_auroc"),
        "has_nan": bool(numeric.isna().any().any()),
        "early_stop_le_4_epochs": bool(len(history) <= 4),
        "peak_gpu_memory_reserved_gb": float(history["peak_gpu_memory_reserved_gb"].max()),
        "mean_epoch_seconds": float((history["train_seconds"] + history["val_seconds"]).mean()),
        "wall_seconds_last_session": round(seconds, 1),
    }
    (res / "train_done.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    last = job.run_dir / "ckpt" / "last.pt"
    if last.is_file():
        last.unlink()
    return info


def prepare_eval_only(job):
    """G2b: copy the saved config of the existing run so the analysis tools can read it."""
    res = job.run_dir / "res"
    res.mkdir(parents=True, exist_ok=True)
    saved = json.loads(job.saved_config.read_text(encoding="utf-8"))
    saved["run_source"] = f"{RUN_SOURCE}-eval"
    saved["checkpoint"] = str(job.checkpoint)
    (res / "config.json").write_text(json.dumps(saved, indent=2), encoding="utf-8")


def run_job(job, config_dir=CONFIG_DIR, eval_args=(), log_dir=EXT_ROOT / "logs", dry_run=False):
    config_path = config_dir / f"{job.name}.yaml"
    if job.checkpoint is not None and not dry_run:
        prepare_eval_only(job)
    for step in job.steps:
        if step_done(job, step):
            continue
        if step != "train" and not job.best_checkpoint.is_file():
            print(f"[{job.name}] {step}: no checkpoint, skipped", flush=True)
            return False
        cmd = step_command(job, step, config_path, list(eval_args))
        print(f"[{job.name}] {step}: {' '.join(cmd)}", flush=True)
        if dry_run:
            continue
        log_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with (log_dir / f"{job.name}.log").open("a", encoding="utf-8") as log:
            log.write(f"\n===== {step} {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n$ {' '.join(cmd)}\n")
            log.flush()
            env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT), "PYTHONUNBUFFERED": "1"}
            code = subprocess.run(cmd, cwd=PROJECT_ROOT, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        seconds = time.time() - started
        info = {}
        if code == 0 and step == "train":
            info = finish_training(job, seconds)
        append_status({
            "run": job.name, "group": job.group, "step": step,
            "start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
            "end": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(seconds, 1),
            "exit_code": code, "info": json.dumps(info) if info else "",
        }, log_dir.parent / "status.csv")
        print(f"[{job.name}] {step}: exit {code} in {seconds / 60:.1f} min {info or ''}", flush=True)
        if code != 0:
            log_text = (log_dir / f"{job.name}.log").read_text(encoding="utf-8", errors="replace")[-20000:]
            if "out of memory" in log_text.lower():
                print(f"[{job.name}] CUDA OOM; see the plan's rule (same change for both arms)", flush=True)
            return False
    return True


# ---------------------------------------------------------------- λ selection (G2a)

def lambda_selection(jobs, auroc_margin=0.01):
    """
    Paper rule on validation only: among λ>0 runs with val macro-AUROC >= baseline - 0.01,
    choose the best average rank over val Pointing / EIB / IoU (Grad-CAM, IoU at the run's
    validation-selected threshold); ties -> smaller λ. One selection per seed.
    """
    import pandas as pd

    rows = []
    for job in jobs:
        if not job.name.startswith("r50_") or job.group not in ("G1a", "G2a"):
            continue
        if "_" in job.name.removeprefix("r50_").rsplit("_s", 1)[0]:
            continue  # variants
        res, loc = job.run_dir / "res" / "best_val_metrics.json", job.run_dir / "loc" / "localization_summary.json"
        if not (res.is_file() and loc.is_file()):
            continue
        val = json.loads(loc.read_text(encoding="utf-8"))["val"]
        cfg = job.config.get("localization_loss", {})
        rows.append({
            "seed": job.config["seed"], "run": job.name,
            "lambda": float(cfg.get("lambda_loc", 0.0)) if cfg.get("enabled") else 0.0,
            "val_macro_auroc": json.loads(res.read_text(encoding="utf-8"))["macro_auroc"],
            "val_pointing": val["macro_pointing_hit_rate"], "val_eib": val["macro_eib"],
            "val_iou": val["macro_iou"],
            "iou_threshold_selected_on_val": json.loads(loc.read_text())["iou_threshold_best_on_validation"],
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    out = []
    for seed, group in table.groupby("seed"):
        group = group.sort_values("lambda").copy()
        base = group[group["lambda"] == 0]
        complete = set(group["lambda"]) >= {0.0, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0}
        floor = float(base["val_macro_auroc"].iloc[0]) - auroc_margin if len(base) else float("nan")
        group["passes_auroc_constraint"] = (group["lambda"] > 0) & (group["val_macro_auroc"] >= floor)
        cand = group[group["passes_auroc_constraint"]].copy()
        for metric in ("val_pointing", "val_eib", "val_iou"):
            cand[f"rank_{metric}"] = cand[metric].rank(ascending=False, method="min")
        cand["mean_rank"] = cand[[c for c in cand.columns if c.startswith("rank_")]].mean(axis=1)
        group = group.merge(cand[["run", "mean_rank"]], on="run", how="left")
        group["grid_complete"] = complete
        group["selected"] = False
        if not cand.empty:
            best = cand.sort_values(["mean_rank", "lambda"]).iloc[0]["run"]
            group.loc[group["run"] == best, "selected"] = True
        out.append(group)
    return pd.concat(out, ignore_index=True)


def selected_test_jobs(jobs):
    """G2a runs whose λ was selected on validation and differs from 1: add the test steps (report only)."""
    path = EXT_ROOT / "g2a_lambda_selection.csv"
    if not path.is_file():
        return []
    import pandas as pd

    table = pd.read_csv(path)
    chosen = set(table.loc[table["selected"] & table["grid_complete"] & (table["lambda"] != 1.0), "run"])
    out = []
    for job in jobs:
        if job.name in chosen and job.group == "G2a":
            test = deepcopy(job)
            test.steps = TRAIN_STEPS
            test.group = "G2a-test"
            out.append(test)
    return out


# ---------------------------------------------------------------- CLI

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--groups", default="G2b,G1a,G1b,G1c,G2a",
                        help="Comma-separated groups, run in this order")
    parser.add_argument("--runs", default="", help="Comma-separated run names (default: all in the groups)")
    parser.add_argument("--list", action="store_true", help="Print jobs and finished steps, then exit")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--select-lambda", action="store_true",
                        help="Apply the validation λ rule to the finished ResNet-50 grid runs and exit")
    parser.add_argument("--smoke", action="store_true",
                        help="1 epoch, evaluation on 128 images, into outputs/ext/smoke (timing check)")
    args = parser.parse_args()

    jobs = build_jobs()
    if args.select_lambda:
        table = lambda_selection(jobs)
        EXT_ROOT.mkdir(parents=True, exist_ok=True)
        table.to_csv(EXT_ROOT / "g2a_lambda_selection.csv", index=False)
        print(table.round(4).to_string(index=False))
        return

    groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    selected = [j for g in groups for j in jobs if j.group == g]
    if "G2a" in groups:
        selected += selected_test_jobs(jobs)
    if args.runs:
        names = {r.strip() for r in args.runs.split(",") if r.strip()}
        selected = [j for j in selected if j.name in names]

    if args.list:
        for job in selected:
            done = [s for s in job.steps if step_done(job, s)]
            print(f"{job.group:8s} {job.name:24s} {len(done)}/{len(job.steps)} {','.join(done)}")
        return

    config_dir, eval_args, log_dir = CONFIG_DIR, (), EXT_ROOT / "logs"
    smoke = None
    if args.smoke:
        smoke = {"epochs": 1}
        config_dir = CONFIG_DIR / "smoke"
        eval_args = ("--max-images", "128", "--n-boot", "20")
        log_dir = EXT_ROOT / "smoke" / "logs"
        for job in selected:
            job.run_root = EXT_ROOT / "smoke" / ("vit_xai" if job.checkpoint else "runs")
    write_configs(jobs, config_dir, smoke)

    failed = []
    for job in selected:
        if not run_job(job, config_dir, eval_args, log_dir, args.dry_run):
            failed.append(job.name)
    print(f"Done. Failed or incomplete: {failed}", flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
