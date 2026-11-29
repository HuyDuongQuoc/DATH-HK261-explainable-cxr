# Analysis of the rerun and seed-44 runs (2026-11-29)

Inputs: run summaries in `results/runs` (seeds 42/43, except the ResNet-50 seed-42 pair)
and full run records in `results/rerun_runs` (ResNet-50 seeds 42 and 44, DenseNet-121
seed 44, mask ablation at ResNet-50 seed 44).

| Path | Content |
| --- | --- |
| `combined/` | `scripts/rq_analysis.py` on all runs used in the paper: RQ1 correlations over the six CNN baselines, RQ2 paired bootstrap for the pairs that have per-image records |
| `ablation/` | Paired bootstrap of the majority and soft targets against `r50_base_s44` (Table IV) |
| `paper_pairs.csv` | The eight backbone-seed pairs behind Table II, from `scripts/paper_tables.py` (seed-42/43 pairs from `results/rq/rq2_paired.csv`) |
| `data_fingerprint.json` | Output of `scripts/verify_dataset_content.py`: hashes of labels, test boxes, pixels and masks of the preprocessed data |

Regenerate the paper tables with `python scripts/paper_tables.py`.
