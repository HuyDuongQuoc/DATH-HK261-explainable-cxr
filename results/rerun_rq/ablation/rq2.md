# RQ2 — effect of the location-aware loss (external test)

## Seed-level summary (unit = training seed)

Each seed contributes one paired difference (λ>0 minus the baseline with the same model, seed and source). `mean_diff ± sd_diff` is over seeds; `n_ci_above_0`/`n_ci_below_0` count seeds whose image-level 95% CI excludes 0; `t_p` is a paired t-test across seeds and `sign_flip_p` an exact sign-flip test (smallest attainable p = 2/2^n). `source = all` pools within-source pairs.

| source | arch | variant | lambda | method | metric | n_seeds | mean_a | mean_b | mean_diff | sd_diff | min_diff | max_diff | n_ci_above_0 | n_ci_below_0 | t_p | sign_flip_p |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| default | ResNet-50 | majority-softplus | 1.0 | classification | macro_auroc | 1 | 0.8649 | 0.8627 | -0.0022 |  | -0.0022 | -0.0022 | 0 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | gradcam | pointing_hit | 1 | 0.241 | 0.3965 | 0.1555 |  | 0.1555 | 0.1555 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | gradcam | eib | 1 | 0.1296 | 0.2604 | 0.1308 |  | 0.1308 | 0.1308 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | gradcam | eib_over_area | 1 | 3.12 | 7.2229 | 4.1029 |  | 4.1029 | 4.1029 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | gradcam | eib_minus_prior | 1 | -0.0175 | 0.1133 | 0.1308 |  | 0.1308 | 0.1308 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | gradcam | iou_mean | 1 | 0.0934 | 0.1265 | 0.0331 |  | 0.0331 | 0.0331 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | pointing_hit | 1 | 0.2785 | 0.2864 | 0.0079 |  | 0.0079 | 0.0079 | 0 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | eib | 1 | 0.1187 | 0.1343 | 0.0156 |  | 0.0156 | 0.0156 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | eib_over_area | 1 | 3.3143 | 3.668 | 0.3537 |  | 0.3537 | 0.3537 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | eib_minus_prior | 1 | -0.0284 | -0.0128 | 0.0156 |  | 0.0156 | 0.0156 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | iou_mean | 1 | 0.0924 | 0.1042 | 0.0118 |  | 0.0118 | 0.0118 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | drop_inside | 1 | 1.0959 | 1.8561 | 0.7601 |  | 0.7601 | 0.7601 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | drop_outside | 1 | -2.0021 | 0.1896 | 2.1917 |  | 2.1917 | 2.1917 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | drop_inside_norm | 1 | 0.2425 | 0.4274 | 0.1848 |  | 0.1848 | 0.1848 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | majority-softplus | 1.0 | occlusion | drop_outside_norm | 1 | -0.446 | 0.0362 | 0.4822 |  | 0.4822 | 0.4822 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | classification | macro_auroc | 1 | 0.8649 | 0.8822 | 0.0173 |  | 0.0173 | 0.0173 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | gradcam | pointing_hit | 1 | 0.241 | 0.4131 | 0.1722 |  | 0.1722 | 0.1722 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | gradcam | eib | 1 | 0.1296 | 0.2695 | 0.1398 |  | 0.1398 | 0.1398 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | gradcam | eib_over_area | 1 | 3.12 | 7.5976 | 4.4776 |  | 4.4776 | 4.4776 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | gradcam | eib_minus_prior | 1 | -0.0175 | 0.1224 | 0.1398 |  | 0.1398 | 0.1398 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | gradcam | iou_mean | 1 | 0.0934 | 0.1271 | 0.0337 |  | 0.0337 | 0.0337 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | pointing_hit | 1 | 0.2785 | 0.3053 | 0.0268 |  | 0.0268 | 0.0268 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | eib | 1 | 0.1187 | 0.1494 | 0.0307 |  | 0.0307 | 0.0307 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | eib_over_area | 1 | 3.3143 | 4.1015 | 0.7872 |  | 0.7872 | 0.7872 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | eib_minus_prior | 1 | -0.0284 | 0.0023 | 0.0307 |  | 0.0307 | 0.0307 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | iou_mean | 1 | 0.0924 | 0.1066 | 0.0142 |  | 0.0142 | 0.0142 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | drop_inside | 1 | 1.0959 | 1.8335 | 0.7375 |  | 0.7375 | 0.7375 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | drop_outside | 1 | -2.0021 | -2.4661 | -0.464 |  | -0.464 | -0.464 | 0 | 1 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | drop_inside_norm | 1 | 0.2425 | 0.3542 | 0.1117 |  | 0.1117 | 0.1117 | 1 | 0 |  | 1.0 |
| default | ResNet-50 | soft-softplus | 1.0 | occlusion | drop_outside_norm | 1 | -0.446 | -0.533 | -0.087 |  | -0.087 | -0.087 | 0 | 1 |  | 1.0 |

## Paired comparison (B = λ>0, A = same-architecture, same-seed baseline; image-level bootstrap CI)

Last-layer Grad-CAM equals the CAM that L_loc optimizes, so localization conclusions should also rest on occlusion and box occlusion (`drop_inside`, `drop_outside`). `eib_minus_prior` compares against the image-independent anatomical prior.

Reading notes:

- `drop_*` are raw logit drops; L_loc changes the logit scale, so compare with `drop_*_norm` (divided by the run's own logit std within each finding).
- `drop_outside` hides the whole image outside the box, which is far out of distribution; an increase does not mean worse localization. The main behavioural evidence is `drop_inside(_norm)`.
- The prior is the same for both runs, so Δ`eib_minus_prior` always equals Δ`eib`; the column is only informative in its a/b values (negative = worse than the average location map).

| arch | source | seed | variant | lambda | method | metric | a | b | diff | ci_low | ci_high | p_two_sided |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ResNet-50 | default | 44 | majority-softplus | 1.0 | classification | macro_auroc | 0.8649 | 0.8627 | -0.0022 | -0.0106 | 0.0053 | 0.546 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | gradcam | pointing_hit | 0.241 | 0.3965 | 0.1555 | 0.1293 | 0.1836 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | gradcam | eib | 0.1296 | 0.2604 | 0.1308 | 0.1236 | 0.1381 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | gradcam | eib_over_area | 3.12 | 7.2229 | 4.1029 | 3.8517 | 4.3776 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | gradcam | eib_minus_prior | -0.0175 | 0.1133 | 0.1308 | 0.1236 | 0.1381 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | gradcam | iou_mean | 0.0934 | 0.1265 | 0.0331 | 0.0268 | 0.0395 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | pointing_hit | 0.2785 | 0.2864 | 0.0079 | -0.0167 | 0.0303 | 0.542 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | eib | 0.1187 | 0.1343 | 0.0156 | 0.0099 | 0.022 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | eib_over_area | 3.3143 | 3.668 | 0.3537 | 0.1577 | 0.5536 | 0.002 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | eib_minus_prior | -0.0284 | -0.0128 | 0.0156 | 0.0099 | 0.022 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | iou_mean | 0.0924 | 0.1042 | 0.0118 | 0.0067 | 0.0177 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | drop_inside | 1.0959 | 1.8561 | 0.7601 | 0.6163 | 0.9117 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | drop_outside | -2.0021 | 0.1896 | 2.1917 | 1.9873 | 2.3885 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | drop_inside_norm | 0.2425 | 0.4274 | 0.1848 | 0.1533 | 0.2181 | 0.0 |
| ResNet-50 | default | 44 | majority-softplus | 1.0 | occlusion | drop_outside_norm | -0.446 | 0.0362 | 0.4822 | 0.4375 | 0.5251 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | classification | macro_auroc | 0.8649 | 0.8822 | 0.0173 | 0.0098 | 0.0249 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | gradcam | pointing_hit | 0.241 | 0.4131 | 0.1722 | 0.1457 | 0.1981 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | gradcam | eib | 0.1296 | 0.2695 | 0.1398 | 0.1315 | 0.1482 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | gradcam | eib_over_area | 3.12 | 7.5976 | 4.4776 | 4.1828 | 4.7726 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | gradcam | eib_minus_prior | -0.0175 | 0.1224 | 0.1398 | 0.1315 | 0.1482 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | gradcam | iou_mean | 0.0934 | 0.1271 | 0.0337 | 0.0273 | 0.0404 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | pointing_hit | 0.2785 | 0.3053 | 0.0268 | 0.0027 | 0.0512 | 0.034 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | eib | 0.1187 | 0.1494 | 0.0307 | 0.0247 | 0.0363 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | eib_over_area | 3.3143 | 4.1015 | 0.7872 | 0.585 | 0.9628 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | eib_minus_prior | -0.0284 | 0.0023 | 0.0307 | 0.0247 | 0.0363 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | iou_mean | 0.0924 | 0.1066 | 0.0142 | 0.0089 | 0.0191 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | drop_inside | 1.0959 | 1.8335 | 0.7375 | 0.5926 | 0.8664 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | drop_outside | -2.0021 | -2.4661 | -0.464 | -0.6795 | -0.2693 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | drop_inside_norm | 0.2425 | 0.3542 | 0.1117 | 0.0853 | 0.1376 | 0.0 |
| ResNet-50 | default | 44 | soft-softplus | 1.0 | occlusion | drop_outside_norm | -0.446 | -0.533 | -0.087 | -0.1323 | -0.046 | 0.0 |

## By finding (mean over pairs, Grad-CAM)

| finding | delta_auroc | delta_auprc | delta_pointing_hit_rate | delta_eib | delta_eib_minus_prior |
|---|---|---|---|---|---|
| Cardiomegaly | -0.0025 | 0.013 | 0.1812 | 0.3877 | 0.3877 |
| Aortic enlargement | 0.0033 | 0.0295 | 0.3136 | 0.3241 | 0.3241 |
| Pleural effusion | 0.0015 | 0.1058 | 0.1937 | 0.1736 | 0.1736 |
| Consolidation | 0.0166 | 0.0142 | 0.2604 | 0.1713 | 0.1713 |
| Infiltration | -0.0006 | 0.0089 | 0.2241 | 0.1673 | 0.1673 |
| ILD | 0.0009 | 0.0093 | 0.1493 | 0.1362 | 0.1362 |
| Pulmonary fibrosis | 0.0029 | 0.0029 | 0.1613 | 0.1128 | 0.1128 |
| Lung Opacity | 0.005 | 0.0065 | 0.1369 | 0.0892 | 0.0892 |
| Pneumothorax | 0.0265 | -0.0071 | 0.2222 | 0.089 | 0.089 |
| Nodule/Mass | 0.0234 | 0.0555 | 0.1506 | 0.0771 | 0.0771 |
| Atelectasis | 0.0179 | 0.0389 | 0.157 | 0.0649 | 0.0649 |
| Other lesion | 0.0032 | 0.0352 | 0.0372 | 0.0429 | 0.0429 |
| Pleural thickening | -0.0009 | 0.033 | 0.0621 | 0.0376 | 0.0376 |
| Calcification | 0.0088 | -0.0182 | 0.0438 | 0.0204 | 0.0204 |
