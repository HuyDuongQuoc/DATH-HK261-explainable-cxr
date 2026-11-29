# RQ2 — effect of the location-aware loss (external test)

## Seed-level summary (unit = training seed)

Each seed contributes one paired difference (λ>0 minus the baseline with the same model, seed and source). `mean_diff ± sd_diff` is over seeds; `n_ci_above_0`/`n_ci_below_0` count seeds whose image-level 95% CI excludes 0; `t_p` is a paired t-test across seeds and `sign_flip_p` an exact sign-flip test (smallest attainable p = 2/2^n). `source = all` pools within-source pairs.

| source | arch | variant | lambda | method | metric | n_seeds | mean_a | mean_b | mean_diff | sd_diff | min_diff | max_diff | n_ci_above_0 | n_ci_below_0 | t_p | sign_flip_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | DenseNet-121 | union-softplus | 1.0 | classification | macro_auroc | 1 | 0.8849 | 0.89 | 0.005 |  | 0.005 | 0.005 | 0 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | gradcam | pointing_hit | 1 | 0.1422 | 0.4158 | 0.2736 |  | 0.2736 | 0.2736 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | gradcam | eib | 1 | 0.0831 | 0.2535 | 0.1704 |  | 0.1704 | 0.1704 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | gradcam | eib_over_area | 1 | 1.9241 | 7.3118 | 5.3877 |  | 5.3877 | 5.3877 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | gradcam | eib_minus_prior | 1 | -0.064 | 0.1064 | 0.1704 |  | 0.1704 | 0.1704 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | gradcam | iou_mean | 1 | 0.0807 | 0.1434 | 0.0628 |  | 0.0628 | 0.0628 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | pointing_hit | 1 | 0.2466 | 0.2606 | 0.014 |  | 0.014 | 0.014 | 0 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | eib | 1 | 0.1158 | 0.1332 | 0.0174 |  | 0.0174 | 0.0174 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | eib_over_area | 1 | 2.9649 | 3.9054 | 0.9405 |  | 0.9405 | 0.9405 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | eib_minus_prior | 1 | -0.0313 | -0.0139 | 0.0174 |  | 0.0174 | 0.0174 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | iou_mean | 1 | 0.0878 | 0.1078 | 0.02 |  | 0.02 | 0.02 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | drop_inside | 1 | 0.7898 | 1.5593 | 0.7695 |  | 0.7695 | 0.7695 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | drop_outside | 1 | -1.8139 | 0.8256 | 2.6395 |  | 2.6395 | 2.6395 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | drop_inside_norm | 1 | 0.2116 | 0.4463 | 0.2347 |  | 0.2347 | 0.2347 | 1 | 0 |  | 1.0 |
| default | DenseNet-121 | union-softplus | 1.0 | occlusion | drop_outside_norm | 1 | -0.4961 | 0.2561 | 0.7523 |  | 0.7523 | 0.7523 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | union-softplus | 1.0 | classification | macro_auroc | 2 | 0.8685 | 0.8842 | 0.0158 | 0.0195 | 0.002 | 0.0296 | 1 | 0 | 0.4575 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | gradcam | pointing_hit | 2 | 0.2204 | 0.3969 | 0.1765 | 0.0254 | 0.1586 | 0.1945 | 2 | 0 | 0.0646 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | gradcam | eib | 2 | 0.1217 | 0.2618 | 0.1401 | 0.0015 | 0.1391 | 0.1412 | 2 | 0 | 0.0049 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | gradcam | eib_over_area | 2 | 2.9336 | 7.6515 | 4.718 | 0.072 | 4.667 | 4.7689 | 2 | 0 | 0.0069 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | gradcam | eib_minus_prior | 2 | -0.0254 | 0.1148 | 0.1401 | 0.0015 | 0.1391 | 0.1412 | 2 | 0 | 0.0049 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | gradcam | iou_mean | 2 | 0.0885 | 0.1262 | 0.0377 | 0.0102 | 0.0305 | 0.0449 | 2 | 0 | 0.1198 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | pointing_hit | 2 | 0.2485 | 0.2843 | 0.0359 | 0.0447 | 0.0043 | 0.0675 | 1 | 0 | 0.4598 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | eib | 2 | 0.1144 | 0.1357 | 0.0213 | 0.0006 | 0.0209 | 0.0217 | 2 | 0 | 0.0118 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | eib_over_area | 2 | 3.0967 | 3.723 | 0.6263 | 0.2725 | 0.4337 | 0.819 | 2 | 0 | 0.19 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | eib_minus_prior | 2 | -0.0327 | -0.0114 | 0.0213 | 0.0006 | 0.0209 | 0.0217 | 2 | 0 | 0.0118 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | iou_mean | 2 | 0.085 | 0.1021 | 0.0171 | 0.0098 | 0.0102 | 0.0241 | 2 | 0 | 0.2442 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | drop_inside | 2 | 0.8467 | 1.3631 | 0.5165 | 0.0607 | 0.4736 | 0.5594 | 2 | 0 | 0.0528 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | drop_outside | 2 | -1.0431 | -0.2021 | 0.841 | 1.4469 | -0.1821 | 1.8642 | 1 | 1 | 0.562 | 1.0 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | drop_inside_norm | 2 | 0.2112 | 0.384 | 0.1728 | 0.032 | 0.1502 | 0.1954 | 2 | 0 | 0.0828 | 0.5 |
| default | ResNet-50 | union-softplus | 1.0 | occlusion | drop_outside_norm | 2 | -0.2375 | -0.0336 | 0.2039 | 0.354 | -0.0464 | 0.4542 | 1 | 1 | 0.5649 | 1.0 |

## Paired comparison (B = λ>0, A = same-architecture, same-seed baseline; image-level bootstrap CI)

Last-layer Grad-CAM equals the CAM that L_loc optimizes, so localization conclusions should also rest on occlusion and box occlusion (`drop_inside`, `drop_outside`). `eib_minus_prior` compares against the image-independent anatomical prior.

Reading notes:

- `drop_*` are raw logit drops; L_loc changes the logit scale, so compare with `drop_*_norm` (divided by the run's own logit std within each finding).
- `drop_outside` hides the whole image outside the box, which is far out of distribution; an increase does not mean worse localization. The main behavioural evidence is `drop_inside(_norm)`.
- The prior is the same for both runs, so Δ`eib_minus_prior` always equals Δ`eib`; the column is only informative in its a/b values (negative = worse than the average location map).

| arch | source | seed | variant | lambda | method | metric | a | b | diff | ci_low | ci_high | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DenseNet-121 | default | 44 | union-softplus | 1.0 | classification | macro_auroc | 0.8849 | 0.89 | 0.005 | -0.0028 | 0.0132 | 0.196 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | gradcam | pointing_hit | 0.1422 | 0.4158 | 0.2736 | 0.2444 | 0.3041 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | gradcam | eib | 0.0831 | 0.2535 | 0.1704 | 0.1617 | 0.1793 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | gradcam | eib_over_area | 1.9241 | 7.3118 | 5.3877 | 5.0365 | 5.7162 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | gradcam | eib_minus_prior | -0.064 | 0.1064 | 0.1704 | 0.1617 | 0.1793 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | gradcam | iou_mean | 0.0807 | 0.1434 | 0.0628 | 0.0566 | 0.0684 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | pointing_hit | 0.2466 | 0.2606 | 0.014 | -0.0123 | 0.0382 | 0.324 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | eib | 0.1158 | 0.1332 | 0.0174 | 0.0115 | 0.024 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | eib_over_area | 2.9649 | 3.9054 | 0.9405 | 0.7479 | 1.1344 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | eib_minus_prior | -0.0313 | -0.0139 | 0.0174 | 0.0115 | 0.024 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | iou_mean | 0.0878 | 0.1078 | 0.02 | 0.0149 | 0.0252 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | drop_inside | 0.7898 | 1.5593 | 0.7695 | 0.6745 | 0.8631 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | drop_outside | -1.8139 | 0.8256 | 2.6395 | 2.4809 | 2.8088 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | drop_inside_norm | 0.2116 | 0.4463 | 0.2347 | 0.2093 | 0.2602 | 0.0 |
| DenseNet-121 | default | 44 | union-softplus | 1.0 | occlusion | drop_outside_norm | -0.4961 | 0.2561 | 0.7523 | 0.7102 | 0.7978 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | classification | macro_auroc | 0.872 | 0.874 | 0.002 | -0.0046 | 0.008 | 0.53 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | gradcam | pointing_hit | 0.1998 | 0.3942 | 0.1945 | 0.1702 | 0.2197 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | gradcam | eib | 0.1138 | 0.255 | 0.1412 | 0.135 | 0.1484 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | gradcam | eib_over_area | 2.7472 | 7.4142 | 4.667 | 4.4216 | 4.9564 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | gradcam | eib_minus_prior | -0.0333 | 0.1079 | 0.1412 | 0.135 | 0.1484 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | gradcam | iou_mean | 0.0837 | 0.1286 | 0.0449 | 0.0396 | 0.0507 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | pointing_hit | 0.2185 | 0.2859 | 0.0675 | 0.0443 | 0.0933 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | eib | 0.1101 | 0.1318 | 0.0217 | 0.0168 | 0.0265 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | eib_over_area | 2.879 | 3.698 | 0.819 | 0.6524 | 0.9913 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | eib_minus_prior | -0.037 | -0.0153 | 0.0217 | 0.0168 | 0.0265 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | iou_mean | 0.0776 | 0.1016 | 0.0241 | 0.019 | 0.0294 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | drop_inside | 0.5974 | 1.1568 | 0.5594 | 0.4907 | 0.6267 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | drop_outside | -0.0842 | -0.2663 | -0.1821 | -0.3088 | -0.0556 | 0.008 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | drop_inside_norm | 0.1798 | 0.3752 | 0.1954 | 0.1728 | 0.2167 | 0.0 |
| ResNet-50 | default | 42 | union-softplus | 1.0 | occlusion | drop_outside_norm | -0.029 | -0.0755 | -0.0464 | -0.0898 | -0.0041 | 0.03 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | classification | macro_auroc | 0.8649 | 0.8944 | 0.0296 | 0.0229 | 0.0366 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | gradcam | pointing_hit | 0.241 | 0.3995 | 0.1586 | 0.1343 | 0.1842 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | gradcam | eib | 0.1296 | 0.2687 | 0.1391 | 0.1318 | 0.1463 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | gradcam | eib_over_area | 3.12 | 7.8889 | 4.7689 | 4.4557 | 5.0685 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | gradcam | eib_minus_prior | -0.0175 | 0.1216 | 0.1391 | 0.1318 | 0.1463 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | gradcam | iou_mean | 0.0934 | 0.1239 | 0.0305 | 0.0242 | 0.0366 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | pointing_hit | 0.2785 | 0.2828 | 0.0043 | -0.0187 | 0.0247 | 0.74 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | eib | 0.1187 | 0.1396 | 0.0209 | 0.0151 | 0.0271 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | eib_over_area | 3.3143 | 3.748 | 0.4337 | 0.2517 | 0.5881 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | eib_minus_prior | -0.0284 | -0.0075 | 0.0209 | 0.0151 | 0.0271 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | iou_mean | 0.0924 | 0.1026 | 0.0102 | 0.0054 | 0.0152 | 0.002 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | drop_inside | 1.0959 | 1.5695 | 0.4736 | 0.3486 | 0.6123 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | drop_outside | -2.0021 | -0.1379 | 1.8642 | 1.6567 | 2.0669 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | drop_inside_norm | 0.2425 | 0.3928 | 0.1502 | 0.1228 | 0.1806 | 0.0 |
| ResNet-50 | default | 44 | union-softplus | 1.0 | occlusion | drop_outside_norm | -0.446 | 0.0082 | 0.4542 | 0.4089 | 0.4981 | 0.0 |

## By finding (mean over pairs, Grad-CAM)

| finding | delta_auroc | delta_auprc | delta_pointing_hit_rate | delta_eib | delta_eib_minus_prior |
|---|---|---|---|---|---|
| Cardiomegaly | 0.0243 | 0.0839 | 0.4405 | 0.5505 | 0.5505 |
| Aortic enlargement | 0.0283 | 0.0549 | 0.6119 | 0.4675 | 0.4675 |
| Infiltration | 0.0061 | -0.0043 | 0.2694 | 0.1836 | 0.1836 |
| Consolidation | 0.0142 | 0.0189 | 0.2591 | 0.1635 | 0.1635 |
| ILD | 0.0044 | 0.03 | 0.2359 | 0.1483 | 0.1483 |
| Pleural effusion | 0.019 | 0.0458 | 0.2095 | 0.1352 | 0.1352 |
| Pulmonary fibrosis | 0.0274 | 0.0149 | 0.2114 | 0.1189 | 0.1189 |
| Lung Opacity | 0.024 | 0.0126 | 0.1771 | 0.0931 | 0.0931 |
| Atelectasis | 0.0023 | 0.0271 | 0.1686 | 0.0782 | 0.0782 |
| Nodule/Mass | 0.0417 | 0.0601 | 0.1541 | 0.0708 | 0.0708 |
| Other lesion | 0.0146 | 0.0142 | 0.1104 | 0.0626 | 0.0626 |
| Pneumothorax | 0.0192 | 0.0458 | 0.1111 | 0.0455 | 0.0455 |
| Pleural thickening | 0.0231 | 0.0421 | 0.0925 | 0.0393 | 0.0393 |
| Calcification | -0.006 | 0.0139 | 0.0657 | 0.0356 | 0.0356 |
