# Kế hoạch thí nghiệm mở rộng (Nhóm 1 + Nhóm 2)

Ngày lập: 2026-11-28. Nhánh: `cleanup`. Paper: `docs/tex/paper/main.tex`, chấm theo `docs/URA-Conf26-Guidelines.md`.

## 0. Bối cảnh và ràng buộc

- Kết quả paper hiện có (`results/runs`, `results/rq`): ResNet-50, DenseNet-121, ViT-GAP × λ ∈ {0, 1} × seed {42, 43}, train trên Modal (A10G). **Không được ghi đè** `results/` hay `outputs/modal_runs/`.
- Checkpoint CNN s42/s43 **không có trên máy** (chỉ có record). Checkpoint ViT-CLS / ViT-GAP s42/s43 có ở `outputs/kaggle_bundle/runs/*/ckpt/best.pt`.
- Phần cứng: RTX 3060 Laptop 6 GB, RAM 15 GB, 16 CPU. Chạy **tuần tự**, một job GPU mỗi lúc. Python: `venv/bin/python` (torch 2.14 + CUDA).
- Thời gian train trên Modal: 0.04–0.37 h/run (đỉnh VRAM ≤ 2.3 GB). Trên 3060 ước tính chậm hơn khoảng 2×; đo thực tế ở run đầu tiên rồi cập nhật ước lượng.
- **Nguyên tắc so sánh**: mọi so sánh cặp (baseline vs biến thể) phải là hai run **train trên cùng phần cứng, cùng seed**. Vì vậy các ablation dùng seed mới train local (44, 45), không ghép với run Modal s42/s43.
- Thư mục output mới: `outputs/ext/runs/<run_name>/{ckpt,res,cls_test,loc_test_gradcam,loc_test_occlusion}`. Checkpoint chỉ giữ `best.pt` (xoá `last.pt` khi run xong để tiết kiệm đĩa).
- Test set ngoài (3,000 ảnh) **không bao giờ** được dùng để chọn mô hình, λ hay threshold.

## 1. Thay đổi code cần làm trước khi chạy

1. **Khoá biến thể trong phân tích** (`src/analysis/rq_data.py`, `src/analysis/rq2.py`):
   - `run_info` đọc thêm `localization_loss.mask`, `localization_loss.activation`, `model.dilate_last_stage` → cột `variant` (ví dụ `union-softplus`, `majority-softplus`, `union-relu`, `soft-softplus`) và `arch` riêng cho ResNet-50 dilated (`"ResNet-50 (dilated)"`, dùng khoá model `resnet50_dilated`).
   - `pairs`: ghép run λ>0 với baseline cùng **(model/arch, seed)**; baseline không có variant (L_loc tắt). Dilated ghép với baseline dilated.
   - Thêm `--hardware`/tag nguồn hoặc lọc theo thư mục để không trộn run Modal và local trong cùng một cặp.
   - Bổ sung bảng tổng hợp **theo seed**: mean ± sd qua seed của Δ (λ=1 − baseline) cho từng arch/metric, và kiểm định ghép cặp theo seed (sign-flip/permutation hoặc t-test ghép cặp; ghi rõ n seed). Đây là phần trả lời E1/E5.
   - Unit test cho `run_info`/`pairs` với variant và dilated.
2. **Hàng đợi chạy** `scripts/run_extensions.py` (hoặc `.sh`): đọc danh sách job, với mỗi job chạy train → evaluate (cls test) → evaluate_localization gradcam → evaluate_localization occlusion + box-occlusion; **bỏ qua bước đã có output** (để resume sau khi bị ngắt); ghi log vào `outputs/ext/logs/<run>.log` và một `outputs/ext/status.csv` (run, bước, bắt đầu, kết thúc, exit code).
3. **Config sinh tự động** vào `configs/ext/` (một file/run, kế thừa config gốc, chỉ đặt `seed`, `localization_loss.*`, `model.dilate_last_stage`). Không sửa 6 config paper gốc.
4. **Nhóm 2b — giải thích riêng cho ViT** (chỉ đánh giá, không train):
   - Khôi phục khả năng **load** ViT-CLS (`vit_b_16`, head CLS) trong `src/models/factory.py` chỉ cho đánh giá (checkpoint `vit_ft_base_s42/s43`); kiểm tra `state_dict` khớp.
   - `src/xai/attention.py`: (a) Chefer et al. ICCV 2021 generic attention explainability (gradient-weighted attention, cộng dồn qua các block, theo lớp), (b) Attention Rollout (Abnar & Zuidema 2020, không theo lớp, chỉ làm mốc tham chiếu). Đầu ra 14×14 → upsample 224 như Grad-CAM.
   - `scripts/evaluate_localization.py --method chefer|rollout` dùng chung metric (EIB, pointing, IoU, prior, box_area).
   - Sanity check: map không rỗng, tổng năng lượng > 0, vài heatmap mẫu lưu ở `outputs/ext/figures/`; ghi lại phân phối norm patch token (artifact token, Darcet et al. 2024) cho phần hạn chế.
5. `python -m pytest -q` phải pass sau mỗi thay đổi code.

## 2. Danh sách thí nghiệm (theo thứ tự ưu tiên)

Ký hiệu: B = baseline (λ=0), L = λ=1 (union, softplus). Seed mới: 44, 45, 46.

### G1a — Thêm seed (ưu tiên 1; trả lời E1/E5)
| Arch | Config | Seed | Số run |
|---|---|---|---|
| ResNet-50 | B, L | 44, 45, 46 | 6 |
| DenseNet-121 | B, L | 44, 45, 46 | 6 |
| ViT-GAP | B, L | 44, 45, 46 | 6 |

Đánh giá đầy đủ: cls test, Grad-CAM test, occlusion + box occlusion test.
Phân tích: với mỗi arch, Δ theo seed (local 44–46, và báo riêng Modal 42–43), mean ± sd, kiểm định ghép cặp theo seed; RQ1 Spearman lặp lại trên các seed mới.

### G1b — Ablation L_loc: mask và activation (ưu tiên 2; trả lời M3)
| Arch | Biến thể (λ=1) | Seed | Số run |
|---|---|---|---|
| ResNet-50, DenseNet-121 | `majority-softplus`, `soft-softplus`, `union-relu` | 44, 45 | 12 |

Baseline B và biến thể mặc định `union-softplus` lấy từ G1a cùng seed. Metric chính: occlusion EIB, pointing, `drop_inside_norm`; phụ: macro-AUROC/AUPRC. Grad-CAM chỉ báo kèm, ghi rõ không độc lập với loss.

### G1c — ResNet-50 dilated, CAM 14×14 (ưu tiên 3; trả lời "heatmap tập trung một điểm")
| Config | Seed | Số run |
|---|---|---|
| R50 dilated B, R50 dilated L | 44, 45, 46 | 6 |

Kiểm tra VRAM (layer4 không stride → feature map 14×14, bộ nhớ tăng); nếu OOM thì giảm batch xuống 8 cho **cả hai** nhánh B và L và ghi lại. So sánh: dilated L vs dilated B (cặp chính) và dilated vs non-dilated cùng seed (bổ sung). Occlusion dùng cùng patch 32/stride 32 cho mọi model nên so sánh được giữa độ phân giải CAM.

### G2a — Lưới λ nhiều seed cho ResNet-50 (ưu tiên 4; trả lời M3 về chọn λ)
| λ | Seed | Số run |
|---|---|---|
| 0.25, 0.5, 2, 5, 10 | 44, 45 | 10 |

(λ=0 và λ=1 dùng lại từ G1a.) Chỉ dùng **validation** để chọn; áp lại đúng tiêu chí đã ghi trong paper (rank trung bình Pointing/EIB/IoU, ràng buộc macro-AUROC ≥ baseline − 0.01, hoà thì chọn λ nhỏ). Báo λ được chọn ở mỗi seed. Chỉ đánh giá test cho λ được chọn nếu nó khác 1 (để báo, không để chọn).

### G2b — Chefer + Rollout cho ViT (ưu tiên 5; không train, có thể chạy xen khi GPU rảnh giữa các job ngắn)
| Checkpoint | Phương pháp | Split |
|---|---|---|
| ViT-CLS s42, s43; ViT-GAP B s42, s43 | chefer, rollout | test |

Kết quả là hàng "robustness của phương pháp giải thích" cho RQ1; **không** dùng cho RQ2 (L_loc tối ưu CAM, không tối ưu attention).

**Tổng**: khoảng 50 run train + 8 lần đánh giá ViT. Ước tính 15–30 giờ GPU local. Thứ tự chạy: G1a (R50 → D121 → ViT-GAP, theo seed 44 trước cho cả 3 arch, rồi 45, rồi 46) → G1b → G1c → G2a; G2b chạy ngay sau khi code xong (ngắn).

## 3. Kiểm tra sau mỗi run

- `history.csv` có đủ epoch, không NaN; `best_val_metrics.json` có `checkpoint_epoch`.
- Run baseline dừng quá sớm (ví dụ ≤ 4 epoch như `r50_base_s42`) thì ghi chú, không chạy lại.
- `scripts/verify_metrics.py outputs/ext/runs` sau mỗi nhóm.
- Giữ một bảng tiến độ trong `outputs/ext/status.csv`; tóm tắt định kỳ vào `results/ext/README.md`.

## 4. Đầu ra cho paper

- `results/ext/` (commit được; không có checkpoint/prediction lớn): báo cáo markdown + CSV cho G1a (multi-seed), G1b (ablation), G1c (dilated), G2a (λ multi-seed), G2b (Chefer/Rollout).
- Mỗi báo cáo nêu: tử số/mẫu số, số seed, CI bootstrap theo ảnh, kiểm định theo seed, và phần không được kết luận (E2–E4).
- Bảng sẵn để chèn: (1) Δ RQ2 mean ± sd qua seed theo arch; (2) ablation mask/activation; (3) dilated vs non-dilated; (4) λ chọn theo seed; (5) EIB/pointing theo phương pháp giải thích cho ViT.

## 5. Không làm

Loss phủ vùng (Dice/IoU), focal/ASL/class-balanced, CLAHE, external validation khác, Streamlit prototype.
