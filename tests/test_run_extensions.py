import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_extensions", ROOT / "scripts" / "run_extensions.py")
rx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rx)


def test_job_list_matches_plan():
    jobs = rx.build_jobs()
    names = [j.name for j in jobs]
    assert len(names) == len(set(names))
    counts = pd.Series([j.group for j in jobs]).value_counts().to_dict()
    assert counts == {"G1a": 18, "G1b": 12, "G1c": 6, "G2a": 10, "G2b": 4}
    assert names[4:10] == ["r50_base_s44", "r50_l1_s44", "d121_base_s44", "d121_l1_s44",
                           "vit_gap_base_s44", "vit_gap_l1_s44"]
    assert not any(n.startswith("vitgap_") for n in names)  # excluded by verify_metrics
    by_name = {j.name: j for j in jobs}
    assert by_name["r50_l1_soft_s45"].config["localization_loss"]["mask"] == "soft"
    assert by_name["d121_l1_relu_s44"].config["localization_loss"]["activation"] == "relu"
    assert by_name["r50dil_base_s46"].config["model"] == {"dilate_last_stage": True}
    assert by_name["r50_l025_s44"].steps == ("train", "loc_val_gradcam")
    assert by_name["vit_cls_base_s42"].checkpoint.name == "best.pt"


def test_generated_configs_load(tmp_path):
    from src.utils.config import load_config

    jobs = rx.build_jobs()
    rx.write_configs(jobs, tmp_path)
    config = load_config(tmp_path / "r50dil_l1_s45.yaml")
    assert config["seed"] == 45 and config["model"]["dilate_last_stage"] is True
    assert config["localization_loss"] == {"enabled": True, "lambda_loc": 1.0, "mask": "union",
                                           "activation": "softplus"}
    assert config["data"]["processed_root"].endswith("kaggle_bundle/data/trainval")
    assert config["run_source"] == rx.RUN_SOURCE
    vit = load_config(tmp_path / "vit_gap_l1_s46.yaml")
    assert vit["model"]["name"] == "vit_b_16_gap" and vit["training"]["learning_rate"] == 2e-5
    base = load_config(tmp_path / "d121_base_s44.yaml")
    assert base["localization_loss"]["enabled"] is False and base["model"]["name"] == "densenet121"
    smoke_dir = tmp_path / "smoke"
    rx.write_configs(jobs, smoke_dir, {"epochs": 1})
    assert load_config(smoke_dir / "r50_base_s44.yaml")["training"]["epochs"] == 1


def test_steps_are_skipped_when_done(tmp_path):
    job = rx.train_job("G1a", "r50", 44, 1.0)
    job.run_root = tmp_path
    (job.run_dir / "res").mkdir(parents=True)
    (job.run_dir / "res" / "train_done.json").write_text("{}")
    (job.run_dir / "cls_test").mkdir()
    (job.run_dir / "cls_test" / "test_metrics.json").write_text("{}")
    assert [s for s in job.steps if not rx.step_done(job, s)] == [
        "loc_val_gradcam", "loc_test_gradcam", "loc_test_occlusion"]
    cmd = rx.step_command(job, "loc_test_occlusion", "cfg.yaml", [])
    assert cmd[-3:] == ["--method", "occlusion", "--box-occlusion"] and "--test-only" in cmd
    assert "0.30" in cmd
    val = rx.step_command(job, "loc_val_gradcam", "cfg.yaml", [])
    assert "--test-only" not in val and val[val.index("--split") + 1] == "val"
    (job.run_dir / "ckpt").mkdir()
    (job.run_dir / "ckpt" / "last.pt").write_text("x")
    assert "--resume" in rx.step_command(job, "train", "cfg.yaml", [])


def _fake_grid_run(root, name, lam, seed, auroc, hit, eib, iou):
    run = root / name
    (run / "res").mkdir(parents=True)
    (run / "loc").mkdir()
    (run / "res" / "best_val_metrics.json").write_text(json.dumps({"macro_auroc": auroc}))
    (run / "loc" / "localization_summary.json").write_text(json.dumps({
        "iou_threshold_best_on_validation": 0.2,
        "val": {"macro_pointing_hit_rate": hit, "macro_eib": eib, "macro_iou": iou},
    }))


def test_lambda_selection_rule(tmp_path, monkeypatch):
    jobs = [j for j in rx.build_jobs() if j.config.get("seed") == 44 and j.name.startswith("r50_")]
    for j in jobs:
        j.run_root = tmp_path
    values = {  # λ: (auroc, hit, eib, iou)
        0.0: (0.950, 0.30, 0.20, 0.15), 0.25: (0.955, 0.50, 0.35, 0.25), 0.5: (0.952, 0.55, 0.36, 0.28),
        1.0: (0.956, 0.60, 0.40, 0.29), 2.0: (0.951, 0.60, 0.40, 0.29), 5.0: (0.945, 0.62, 0.45, 0.30),
        10.0: (0.930, 0.70, 0.50, 0.35),  # fails the AUROC constraint
    }
    for j in jobs:
        loc = j.config["localization_loss"]
        lam = loc["lambda_loc"] if loc["enabled"] else 0.0
        if j.name.endswith(("_majority_s44", "_soft_s44", "_relu_s44")):
            continue
        _fake_grid_run(tmp_path, j.name, lam, 44, *values[lam])
    table = rx.lambda_selection(jobs)
    assert set(table["lambda"]) == set(values)
    assert not table.loc[table["lambda"] == 10.0, "passes_auroc_constraint"].item()
    assert not table.loc[table["lambda"] == 0.0, "passes_auroc_constraint"].item()
    # 1 and 2 tie on every metric (5 fails nothing: 0.945 >= 0.940) -> 5 has best ranks
    assert table.loc[table["selected"], "lambda"].tolist() == [5.0]
    assert table["grid_complete"].all()


def test_lambda_selection_ties_go_to_smaller_lambda(tmp_path):
    jobs = [j for j in rx.build_jobs() if j.config.get("seed") == 45 and j.name.startswith("r50_")
            and not j.name.endswith(("_majority_s45", "_soft_s45", "_relu_s45"))]
    for j in jobs:
        j.run_root = tmp_path
        loc = j.config["localization_loss"]
        lam = loc["lambda_loc"] if loc["enabled"] else 0.0
        best = lam in (1.0, 2.0)
        _fake_grid_run(tmp_path, j.name, lam, 45, 0.95, 0.6 if best else 0.4, 0.4 if best else 0.3,
                       0.3 if best else 0.2)
    table = rx.lambda_selection(jobs)
    assert table.loc[table["selected"], "lambda"].tolist() == [1.0]
