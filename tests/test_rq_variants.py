import json

import numpy as np
import pandas as pd
import pytest

from src.analysis import rq2
from src.analysis.rq_data import collect_runs, run_info

FINDINGS = ["A", "B"]


def make_run(root, name, model, lam, seed, eib, mask=None, activation=None, dilated=False, n_images=30):
    rng = np.random.default_rng(abs(hash((name, seed))) % 2**32)
    run = root / name
    (run / "res").mkdir(parents=True)
    loc = {"enabled": lam > 0, "lambda_loc": lam or 0.25}
    if mask:
        loc["mask"] = mask
    if activation:
        loc["activation"] = activation
    model_cfg = {"name": model}
    if dilated:
        model_cfg["dilate_last_stage"] = True
    (run / "res" / "config.json").write_text(json.dumps({
        "seed": seed, "model": model_cfg, "localization_loss": loc,
        "training": {"loss": {"name": "weighted_bce"}},
    }))
    folder = run / "loc_test_occlusion"
    folder.mkdir()
    records = pd.DataFrame([
        {"image_id": f"img{i}", "finding": f, "eib": float(np.clip(eib + rng.normal(0, 0.01), 0, 1)),
         "pointing_hit": 1}
        for f in FINDINGS for i in range(n_images)
    ])
    records.to_csv(folder / "test_localization_records.csv", index=False)
    records.groupby("finding").agg(n_pairs=("eib", "size"), eib=("eib", "mean")).reset_index().to_csv(
        folder / "test_localization_by_finding.csv", index=False)
    return run


def test_run_info_variant_dilated_source(tmp_path):
    base = make_run(tmp_path, "r50_base_s44", "resnet50", 0, 44, 0.1, mask="majority")
    default = make_run(tmp_path, "r50_l1_s44", "resnet50", 1.0, 44, 0.3)
    relu = make_run(tmp_path, "r50_l1_relu_s44", "resnet50", 1.0, 44, 0.3, activation="relu")
    dil = make_run(tmp_path, "r50dil_l1_s44", "resnet50", 1.0, 44, 0.3, mask="soft", dilated=True)
    assert run_info(base)["variant"] == "baseline"  # mask is ignored when L_loc is off
    assert run_info(default)["variant"] == "union-softplus"
    assert run_info(relu)["variant"] == "union-relu"
    info = run_info(dil, source="local")
    assert (info["model"], info["arch"], info["variant"], info["dilated"], info["source"]) == (
        "resnet50_dilated", "ResNet-50 (dilated)", "soft-softplus", True, "local")
    assert run_info(base)["source"] == "default"


def test_pairs_never_mix_dilation_or_source(tmp_path):
    modal, local = tmp_path / "modal", tmp_path / "local"
    make_run(modal, "r50_base_s44", "resnet50", 0, 44, 0.1)
    make_run(modal, "r50_l1_s44", "resnet50", 1.0, 44, 0.3)
    make_run(local, "r50_base_s44", "resnet50", 0, 44, 0.12)
    make_run(local, "r50_l1_s44", "resnet50", 1.0, 44, 0.35)
    make_run(local, "r50_l1_major_s44", "resnet50", 1.0, 44, 0.33, mask="majority")
    make_run(local, "r50_l2_s44", "resnet50", 2.0, 44, 0.4)
    make_run(local, "r50dil_l1_s44", "resnet50", 1.0, 44, 0.3, dilated=True)  # no dilated baseline
    make_run(local, "r50_l1_s45", "resnet50", 1.0, 45, 0.3)  # no s45 baseline
    runs = collect_runs([f"modal={modal}", f"local={local}"])
    assert set(runs["source"]) == {"modal", "local"}
    got = sorted((g["source"], b["run"], g["run"]) for b, g in rq2.pairs(runs))
    assert got == [
        ("local", "r50_base_s44", "r50_l1_major_s44"),
        ("local", "r50_base_s44", "r50_l1_s44"),
        ("local", "r50_base_s44", "r50_l2_s44"),
        ("modal", "r50_base_s44", "r50_l1_s44"),
    ]
    for base, guided in rq2.pairs(runs):
        assert base["source"] == guided["source"]
        assert base["path"].startswith(str(tmp_path / guided["source"]))
    make_run(local, "r50dil_base_s44", "resnet50", 0, 44, 0.1, dilated=True)
    runs = collect_runs([f"modal={modal}", f"local={local}"])
    dilated = [(b["run"], g["run"]) for b, g in rq2.pairs(runs) if g["model"] == "resnet50_dilated"]
    assert dilated == [("r50dil_base_s44", "r50dil_l1_s44")]


def test_seed_summary_and_sign_flip(tmp_path):
    for seed, gain in ((44, 0.2), (45, 0.25), (46, 0.15)):
        make_run(tmp_path, f"r50_base_s{seed}", "resnet50", 0, seed, 0.1)
        make_run(tmp_path, f"r50_l1_s{seed}", "resnet50", 1.0, seed, 0.1 + gain)
    runs = collect_runs([f"local={tmp_path}"])
    paired = rq2.paired_table(runs, FINDINGS, n_boot=50)
    assert set(paired["source"]) == {"local"} and set(paired["variant"]) == {"union-softplus"}
    summary = rq2.seed_summary(paired)
    row = summary[(summary.method == "occlusion") & (summary.metric == "eib")].iloc[0]
    assert row.n_seeds == 3 and row.seeds == "44,45,46"
    assert row.mean_diff == pytest.approx(0.2, abs=0.01)
    assert row.sd_diff == pytest.approx(0.05, abs=0.01)
    assert row.n_ci_above_0 == 3 and row.t_p < 0.05
    assert row.sign_flip_p == pytest.approx(0.25) and row.min_sign_flip_p == pytest.approx(0.25)
    assert "Seed-level summary" in rq2.to_markdown(paired, pd.DataFrame(), summary)


def test_sign_flip_p_values():
    assert rq2.sign_flip_p([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2 / 16)
    assert rq2.sign_flip_p([1.0, -1.0]) == pytest.approx(1.0)
    assert np.isnan(rq2.sign_flip_p([]))


def test_seed_summary_pools_sources(tmp_path):
    paired = pd.DataFrame([
        {"arch": "ResNet-50", "source": src, "seed": seed, "variant": "union-softplus", "lambda": 1.0,
         "method": "occlusion", "metric": "eib", "a": 0.1, "b": 0.1 + d, "diff": d,
         "ci_low": d - 0.01, "ci_high": d + 0.01}
        for src, seed, d in (("modal", 42, 0.1), ("modal", 43, 0.2), ("local", 44, 0.3))
    ])
    summary = rq2.seed_summary(paired).set_index("source")
    assert summary.loc["modal", "n_seeds"] == 2 and summary.loc["local", "n_seeds"] == 1
    assert summary.loc["all", "n_seeds"] == 3
    assert summary.loc["all", "mean_diff"] == pytest.approx(0.2)
    assert np.isnan(summary.loc["local", "sd_diff"])
