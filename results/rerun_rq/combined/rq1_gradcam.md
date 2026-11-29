# RQ1 — classification vs localization (test, gradcam)

## By architecture (baselines λ=0, macro over findings)

| arch | n_seeds | auroc_mean | auroc_std | auprc_mean | auprc_std | pointing_hit_rate_mean | pointing_hit_rate_std | eib_mean | eib_std | eib_over_area_mean | eib_over_area_std | eib_minus_prior_mean | eib_minus_prior_std | iou_mean_mean | iou_mean_std | auroc_rank | auprc_rank | pointing_hit_rate_rank | eib_rank | eib_over_area_rank | eib_minus_prior_rank | iou_mean_rank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 3 | 0.8797 | 0.0054 | 0.3377 | 0.0164 | 0.1618 | 0.0172 | 0.0846 | 0.0014 | 2.0265 | 0.0934 | -0.0625 | 0.0014 | 0.0861 | 0.0053 | 1.0 | 1.0 | 2.0 | 2.0 | 2.0 | 2.0 | 1.0 |
| ResNet-50 | 3 | 0.8707 | 0.0052 | 0.319 | 0.0078 | 0.2095 | 0.0279 | 0.1167 | 0.0118 | 2.8131 | 0.2799 | -0.0304 | 0.0118 | 0.0855 | 0.0072 | 2.0 | 2.0 | 1.0 | 1.0 | 1.0 | 1.0 | 2.0 |

Notes:

- The anatomical prior (mean training union mask, image-independent) has EIB ≈ 0.147. `eib_minus_prior` < 0 means the explanation is less concentrated in the box than this fixed location map.
- Grad-CAM pointing uses each model's native grid (CNN 7×7, ViT 14×14), so it is not fully comparable between CNN and ViT; occlusion uses the same 7×7 grid for every model.

## Spearman correlation

`within_finding_spearman`: Spearman across baseline runs within each finding, averaged over findings (bootstrap CI over findings). `pooled_spearman` pools all run × finding pairs and is therefore dominated by finding difficulty.

| cls_metric | loc_metric | within_finding_spearman | within_ci_low | within_ci_high | n_findings | runs_per_finding | pooled_spearman | n_units |
|---|---|---|---|---|---|---|---|---|
| auroc | pointing_hit_rate | -0.048 | -0.291 | 0.194 | 14 | 6 | 0.631 | 84 |
| auroc | eib | -0.114 | -0.339 | 0.106 | 14 | 6 | 0.68 | 84 |
| auroc | eib_over_area | -0.155 | -0.343 | 0.029 | 14 | 6 | 0.542 | 84 |
| auroc | eib_minus_prior | -0.114 | -0.343 | 0.102 | 14 | 6 | 0.21 | 84 |
| auroc | iou_mean | 0.061 | -0.11 | 0.241 | 14 | 6 | 0.715 | 84 |
| auprc | pointing_hit_rate | -0.027 | -0.278 | 0.216 | 14 | 6 | 0.56 | 84 |
| auprc | eib | -0.155 | -0.392 | 0.078 | 14 | 6 | 0.539 | 84 |
| auprc | eib_over_area | -0.143 | -0.376 | 0.106 | 14 | 6 | 0.411 | 84 |
| auprc | eib_minus_prior | -0.155 | -0.4 | 0.098 | 14 | 6 | -0.194 | 84 |
| auprc | iou_mean | 0.041 | -0.18 | 0.265 | 14 | 6 | 0.593 | 84 |

## Intervention with L_loc (λ>0 minus the same-architecture, same-seed baseline)

| arch | seed | source | variant | lambda | run | baseline_run | delta_auroc | delta_auprc | delta_pointing_hit_rate | delta_eib | delta_eib_over_area | delta_eib_minus_prior | delta_iou_mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | 42 | default | union-softplus | 1.0 | d121_l1_s42 | d121_base_s42 | 0.0159 | 0.0484 | 0.236 | 0.163 | 4.9595 | 0.163 | 0.0503 |
| DenseNet-121 | 43 | default | union-softplus | 1.0 | d121_l1_s43 | d121_base_s43 | 0.0144 | 0.0281 | 0.2129 | 0.1483 | 4.3794 | 0.1483 | 0.0524 |
| DenseNet-121 | 44 | default | union-softplus | 1.0 | d121_l1_s44 | d121_base_s44 | 0.005 | 0.0163 | 0.2736 | 0.1704 | 5.3877 | 0.1704 | 0.0628 |
| ResNet-50 | 42 | default | union-softplus | 1.0 | r50_l1_s42 | r50_base_s42 | 0.002 | 0.0227 | 0.1945 | 0.1412 | 4.667 | 0.1412 | 0.0449 |
| ResNet-50 | 43 | default | union-softplus | 1.0 | r50_l1_s43 | r50_base_s43 | 0.0073 | 0.0373 | 0.2165 | 0.1616 | 5.3071 | 0.1616 | 0.0437 |
| ResNet-50 | 44 | default | union-softplus | 1.0 | r50_l1_s44 | r50_base_s44 | 0.0296 | 0.0615 | 0.1586 | 0.1391 | 4.7689 | 0.1391 | 0.0305 |
