# 01 — Audit nghiên cứu (Phase A)

*Chi tiết: `research/reports/PHASE_A_AUDIT.md`, `PHASE_A_HYPOTHESIS_REVIEW.md`, `PHASE_A_STATISTICAL_AUDIT.md`;
ISSUES A24, A37–A56; FINDINGS F29–F32.*

## Toàn vẹn registry và mã

| Kiểm tra | Kết quả |
|---|---|
| Registry đầu phiên | 509 run (491 ok / 17 superseded / 1 invalid), 0 trùng run_id, 195 `nogit`, đúng 4 run có NaN |
| Bảng cũ có lấy nhầm run không (A37) | **không**: 0 / 307 ô khác giữa "run cuối file" và "run code mới nhất" |
| A24 (NaN của ORACLE) | **đã tìm ra gốc**: `chain_kernel` trước commit 3c497f9 chuẩn hoá hàng toàn 0 thành NaN (khe giữa 2 block nordseg). Code hiện tại: ORACLE hữu hạn, R@1 0.863 |
| Reset âm thầm (A42) | đã đếm; 0 sự kiện, 0 đầu vào không hữu hạn trên mọi ô đã kiểm |
| Tái lập | canary W0: R@1 trùng tuyệt đối, NLL lệch ≤ 1e-7 khi khác nền tảng (A48). Bản sao S1 trong E38: 122/126 ô trùng tuyệt đối; 4 ô E18 cũ (27–28/11) không tái lập trên code hiện tại → [R] (A54) |
| Gộp đợt W1 (A53) | lần gộp đầu nhân bản dòng; đã hoàn tác, gộp lại từ worktree, 236 dòng = số job, từng file trùng byte với output kernel |
| Lỗi ECE cũ (A49) | `metrics.ece` bỏ sót frame có độ tin cậy > 1 do float32 → ECE cũ hơi thấp; đã sửa, ECE mới tính lại từ blockstats |
| Môi trường (A40, A47) | container mới thiếu scipy; clone shallow (52 / 203 commit) → `requirements.txt`, `git fetch --unshallow` |

## Thống kê (A38, A45)

- 7 dataset chỉ có 2–5 sequence test → CI theo sequence vô nghĩa ở đó. Quy tắc mới: < 10 đơn vị thì dùng khối con 50 frame và gắn cờ "few-cluster".
- Run cũ không lưu dữ liệu theo khối → mọi run mới lưu `blockstats.npz`.
- Đếm lại non-inferiority, W/T/L theo CI và meta-analysis theo dataset: `PHASE_A_STATISTICAL_AUDIT.md`; tóm tắt ở `05_STATISTICAL_ANALYSIS.md`.
- E37 đếm lại theo CI: offline HMM so với SeqSLAM căn giữa 37/45/9 (bảng cũ theo điểm: 49/26/16), online 51/36/4 (cũ 60/17/14).

## Giả thuyết (mục tiêu A4)

| H | Trạng thái 30/11 | Bằng chứng |
|---|---|---|
| H2 chữ U ngược | **bác bỏ** | c = +0.19 [−0.64, +0.73] trên 126 ô / 21 dataset (F30) |
| H28 gain chuẩn hoá do chế độ quyết định | ủng hộ | độ dốc +0.009 [−0.23, +0.20]; G0 0.90, G1 0.46, G3 0.30, RobotCar 0.24, MSLS 0.08 |
| H5 ρ̂ tăng theo tốc độ frame | ủng hộ | 0.80 / 0.71 / 0.55 (stride 1/2/5); ≥ 0.3 trên 5/5 (F31) |
| H6b β = 1/VIF | **không đạt** | 4/8; nhưng β∞ = (1−ρ̂)/(1+ρ̂) trong ±0.06 của β* trên 7/9 dataset (trừ 4Seasons) |
| H10 nút thắt ở emission | ủng hộ 4/4 | emission oracle xoá 83–99 % lỗi, transition oracle −3…83 % (F32) |
| H13 chuyển giao | ủng hộ (2 dataset) | E21 |
| H24 bộ chọn S3 hơn v1 | **bác bỏ** | F36: +0.0008 [−0.0013, +0.0030]; trượt 5/5 tiêu chí B6 |
| H25 BMA trong HMM (IMMB) | **bác bỏ** | 44 % ô (cần 90 %) |
| H26 stacking | ủng hộ | NLL ≤ S3 trên 16/21 dataset; R@1 +0.004 so với v1 |
| H27 dự đoán chế độ | **bác bỏ** | LODO 0.38 so với đa số 0.50 (F38) |
| H34 lặp lại trên tập xác nhận | ủng hộ [V] | 13/14 NI; v1 thua trên Oxford:alt với descriptor mạnh |

## Rà soát code độc lập (D19)

- Trước khi chạy hết đợt W1, W1 được tạm dừng sau 26 / 75 phiên.
- Một agent độc lập rà toàn bộ code mới. Không tìm thấy rò rỉ test. Các lỗi tìm được đã sửa: cross-fit theo khúc (A51), ECE (A49), lưới LV, hội tụ stacking, hiệu năng (nhớ đệm kernel nhanh khoảng 12–25 %).
- Lựa chọn họ mô hình của mọi ô được tính lại hậu kỳ bằng quy tắc đã sửa. Kết quả test không phụ thuộc vào fold, nên không cần chạy lại.
