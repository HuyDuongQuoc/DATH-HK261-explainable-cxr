# RQ1 — classification vs localization (test, occlusion)

## By architecture (baselines λ=0, macro over findings)

| arch | n_seeds | auroc_mean | auroc_std | auprc_mean | auprc_std | pointing_hit_rate_mean | pointing_hit_rate_std | eib_mean | eib_std | eib_over_area_mean | eib_over_area_std | eib_minus_prior_mean | eib_minus_prior_std | iou_mean_mean | iou_mean_std | auroc_rank | auprc_rank | pointing_hit_rate_rank | eib_rank | eib_over_area_rank | eib_minus_prior_rank | iou_mean_rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 3 | 0.8797 | 0.0054 | 0.3377 | 0.0164 | 0.2366 | 0.0299 | 0.1115 | 0.0074 | 2.9702 | 0.2008 | -0.0356 | 0.0074 | 0.0898 | 0.0084 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| ResNet-50 | 3 | 0.8707 | 0.0052 | 0.319 | 0.0078 | 0.2326 | 0.0407 | 0.1096 | 0.0093 | 2.9495 | 0.3353 | -0.0375 | 0.0093 | 0.0796 | 0.0119 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 | 2.0 |

Notes:

- The anatomical prior (mean training union mask, image-independent) has EIB ≈ 0.147. `eib_minus_prior` < 0 means the explanation is less concentrated in the box than this fixed location map.

## Spearman correlation

`within_finding_spearman`: Spearman across baseline runs within each finding, averaged over findings (bootstrap CI over findings). `pooled_spearman` pools all run × finding pairs and is therefore dominated by finding difficulty.

| cls_metric | loc_metric | within_finding_spearman | within_ci_low | within_ci_high | n_findings | runs_per_finding | pooled_spearman | n_units |
|---|---|---|---|---|---|---|---|---|
| auroc | pointing_hit_rate | 0.026 | -0.265 | 0.303 | 14 | 6 | 0.621 | 84 |
| auroc | eib | -0.004 | -0.2 | 0.2 | 14 | 6 | 0.662 | 84 |
| auroc | eib_over_area | -0.061 | -0.269 | 0.147 | 14 | 6 | 0.528 | 84 |
| auroc | eib_minus_prior | -0.004 | -0.192 | 0.196 | 14 | 6 | 0.302 | 84 |
| auroc | iou_mean | -0.139 | -0.384 | 0.135 | 14 | 6 | 0.64 | 84 |
| auprc | pointing_hit_rate | 0.018 | -0.29 | 0.336 | 14 | 6 | 0.566 | 84 |
| auprc | eib | 0.086 | -0.171 | 0.376 | 14 | 6 | 0.617 | 84 |
| auprc | eib_over_area | 0.176 | -0.049 | 0.384 | 14 | 6 | 0.484 | 84 |
| auprc | eib_minus_prior | 0.086 | -0.184 | 0.351 | 14 | 6 | -0.029 | 84 |
| auprc | iou_mean | 0.049 | -0.237 | 0.327 | 14 | 6 | 0.55 | 84 |

## Intervention with L_loc (λ>0 minus the same-architecture, same-seed baseline)

| arch | seed | source | variant | lambda | run | baseline_run | delta_auroc | delta_auprc | delta_pointing_hit_rate | delta_eib | delta_eib_over_area | delta_eib_minus_prior | delta_iou_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 42 | default | union-softplus | 1.0 | d121_l1_s42 | d121_base_s42 | 0.0159 | 0.0484 | 0.0647 | 0.0312 | 0.8788 | 0.0312 | 0.0291 |
| DenseNet-121 | 43 | default | union-softplus | 1.0 | d121_l1_s43 | d121_base_s43 | 0.0144 | 0.0281 | 0.0135 | 0.0088 | 0.3769 | 0.0088 | 0.008 |
| DenseNet-121 | 44 | default | union-softplus | 1.0 | d121_l1_s44 | d121_base_s44 | 0.005 | 0.0163 | 0.014 | 0.0174 | 0.9405 | 0.0174 | 0.02 |
| ResNet-50 | 42 | default | union-softplus | 1.0 | r50_l1_s42 | r50_base_s42 | 0.002 | 0.0227 | 0.0675 | 0.0217 | 0.819 | 0.0217 | 0.0241 |
| ResNet-50 | 43 | default | union-softplus | 1.0 | r50_l1_s43 | r50_base_s43 | 0.0073 | 0.0373 | 0.078 | 0.0287 | 0.7454 | 0.0287 | 0.0296 |
| ResNet-50 | 44 | default | union-softplus | 1.0 | r50_l1_s44 | r50_base_s44 | 0.0296 | 0.0615 | 0.0043 | 0.0209 | 0.4337 | 0.0209 | 0.0102 |
