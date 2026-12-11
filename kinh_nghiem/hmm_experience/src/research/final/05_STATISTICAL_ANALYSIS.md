# 05 — Phân tích thống kê

*Mã: `research/audit/stats_w1.py` (bootstrap cụm, NI, W/T/L, meta-analysis), `family_contrasts.py`, `h27_regime.py`,
`h2_gain_curve.py`. Báo cáo sinh tự động: `PHASE_A_STATISTICAL_AUDIT.md`, `FAMILY_CONTRASTS.md`, `H27_REGIME_PREDICTION.md`,
`E37_OFFLINE_RECOUNT.md`, `H2_H28_GAIN_CURVE.md`.*

## 1. Phương pháp

| Vấn đề | Cách xử lý |
|---|---|
| Frame trong một sequence phụ thuộc nhau | bootstrap theo **cụm = sequence test** (2 000 lần lặp), dữ liệu đủ từ `blockstats.npz` (khối 50 frame) |
| Ô có < 10 sequence test (few-cluster, A38) | bootstrap theo khối con 50 frame, gắn cờ `*`; khoảng tin cậy hẹp hơn thực tế, phải đọc thận trọng |
| Nhiều descriptor trên cùng dataset | dùng chung đơn vị test, nên resample **chung** rồi lấy trung bình (không giả độc lập) |
| Gộp nhiều dataset | DerSimonian–Laird random effects, có khoảng dự báo. SE sàn 0.001 (A56: dataset có hai phương pháp trùng nhau làm trọng số vô hạn). Kèm trung bình không trọng số với CI t và đếm +/0/− |
| Non-inferiority | cận dưới một phía 95 % của ΔR@1 > −0.005 |
| Thắng / hoà / thua | theo CI hai phía 95 % (thay cho ngưỡng điểm ±0.005 của bảng cũ) |
| Đối chiếu chính (Holm họ F4) | ΔR@1 và ΔNLL theo dataset của S3 so với S1 |

## 2. Đối chiếu chính (đăng ký trước)

| Đối chiếu | Gộp DL [CI 95 %] | Trung bình không trọng số [CI] | +/0/− |
|---|---|---|---|
| ΔR@1 S3 − S1 | +0.0008 [−0.0013, +0.0030] | −0.003 [−0.012, +0.006] | 4/12/5 |
| ΔNLL S3 − S1 | −0.0004 [−0.0040, +0.0032] | +0.005 [−0.049, +0.057] | 4/13/4 |

→ **Không có ý nghĩa**, kể cả trước khi hiệu chỉnh Holm. Giả thuyết "bộ chọn v2 (S3) tốt hơn v1" **không được ủng hộ**.

Đối chiếu phụ (đăng ký trước, H26):

| Đối chiếu | Gộp DL [CI] | Không trọng số [CI] | +/0/− |
|---|---|---|---|
| ΔR@1 S4 − S1 | +0.0041 [+0.0016, +0.0066] | +0.005 [+0.000, +0.010] | 10/10/1 |
| ΔNLL S4 − S1 | −0.038 [−0.050, −0.027] | −0.098 [−0.151, −0.044] | 3/2/16 |

## 3. Lợi ích của HMM theo chế độ (câu hỏi 1–2)

| Đối chiếu | Gộp | Khoảng dự báo | +/0/− |
|---|---|---|---|
| S4 − ảnh đơn | +0.138 [+0.113, +0.163] | [+0.019, +0.256] | 20/1/0 |
| S4 − SeqSLAM nhân quả | +0.052 [+0.038, +0.065] | [−0.010, +0.113] | 16/5/0 |

- I² = 0.98: lợi ích phụ thuộc mạnh vào dataset.
- H2 (chữ U ngược theo độ khó) bị bác bỏ (F30).
- H28 được ủng hộ: tỉ lệ lỗi ảnh đơn mà HMM sửa được do **chế độ** quyết định:

  | Chế độ | G0 | G1 | G3 | RobotCar | MSLS |
  |---|---|---|---|---|---|
  | Tỉ lệ lỗi được sửa | 0.90 | 0.46 | 0.30 | 0.24 | 0.08 |

## 4. So sánh các họ mô hình (câu hỏi 3–5, `FAMILY_CONTRASTS.md`)

Gộp DL trên 21 dataset; G1 = vận tốc thay đổi.

| Đối chiếu | Tất cả | G1 | G0 | G2 | Đọc |
|---|---|---|---|---|---|
| LV − fixed | −0.031 [−0.043, −0.019]; 2/4/15 | −0.018 (2/3/2) | −0.052 | −0.055 | LV một mình **hại** |
| LV+ME − LV | +0.017 [+0.011, +0.024]; 13/8/0 | +0.027 | +0.007 | +0.004 | emission thay đổi ngoại quan cứu LV một phần |
| IMM − LV | +0.036 [+0.026, +0.045]; 16/4/1 | +0.056 | +0.041 | +0.034 | **IMM sửa được hạn chế của LV** |
| IMM − fixed | +0.002 [−0.004, +0.007]; 5/9/7 | **+0.038 [+0.016, +0.060]** (5/2/0) | −0.012 | −0.021 | vận tốc ẩn chỉ có lợi ở G1 |
| IMMB − IMM | −0.004 [−0.007, −0.002]; 0/11/10 | −0.007 | −0.003 | −0.005 | mode rộng không giúp (H25 bác bỏ: 44 % ô so với ngưỡng 90 %) |
| IA − LV+ME | +0.001 [−0.003, +0.004]; 5/12/4 | +0.007 (ns) | +0.002 | −0.010 | **IA không có lợi độc lập** về R@1 |

## 5. Dự đoán chế độ (H27, tiêu chí B6 #4)

Cây độ sâu 2, leave-one-dataset-out (LODO), 113 ô / 16 nhóm dataset:

| Dự đoán | Độ chính xác cây | Baseline đa số | Kết luận |
|---|---|---|---|
| Họ được chọn | 0.38 | 0.50 | không dự đoán được |
| HMM có lợi > 0.005 | 0.82 | 0.87 | không hơn baseline |

→ **H27 bác bỏ**. Các đặc trưng D1–D8 chỉ dùng calibration không dự đoán được họ tốt nhất qua dataset khác.

## 6. Các giới hạn thống kê còn lại

- 7 dataset few-cluster (Oxford, 4s2, Boreas, NCLT, QUT ×2, St Lucia). CI theo khối con đánh giá thấp phụ thuộc dài hạn.
- Tập xác nhận nhỏ (14 ô, 4/14 few-cluster). Bằng chứng [V] chỉ cho các kết luận lặp lại rõ ràng.
- Nhiều đối chiếu thăm dò (họ mô hình, chế độ) không hiệu chỉnh đa kiểm định. Chúng là mô tả [S], chỉ đối chiếu F4 là chính.

## 7. PROTOCOL v3 (W3 / E52): quy tắc quyết định chấm tự động

- Script `research/audit/stats_e52.py`, output `W3_STATS_E52.md` và `.json`. Phương pháp như §1: bootstrap cụm, DL với SE sàn 1e-3.
- Mọi mệnh đề dev chấm trên cả dev (126 ô) và dev + E49 (140 ô), vì câu chữ protocol cho phép hai cách đọc (A62). Hai cách cho cùng kết luận.

| Giả thuyết | Quy tắc | Kết quả dev | Kết luận |
|---|---|---|---|
| H35 | NI trên tập xác nhận v2 + ΔNLL(H35 − S1) < 0 và cận dưới ΔR@1 > −0.002 | xác nhận 6/6 + 13/13; NLL −0.075 [−0.096, −0.054]; R@1 +0.007 [+0.004, +0.010] | **đạt** |
| H36 (AR) | ΔNLL(AR − fixed) < 0, cận dưới ΔR@1 > −0.005 | NLL −0.042 [−0.057, −0.028]; R@1 +0.001 [−0.001, +0.003] | **đạt** |
| H37 (HUB) | như H36 | NLL −0.005 [−0.021, +0.011]; R@1 +0.001 [−0.002, +0.004] | **không đạt** |
| H38 | ΔNLL(S4v3 − S4_e38) < 0 | −0.018 [−0.023, −0.012] | **đạt** |

**Minh bạch (A63):** script đã được chạy thử trên 148/153 ô khi 5 phiên Boreas còn chạy. Trên tập con đó H37 vượt ngưỡng; trên tập đầy đủ thì không. Kết luận chỉ lấy từ tập đầy đủ đăng ký trước.

**Tái lập trên một phiên bản code:** các đối chiếu họ mô hình của E52 (`FAMILY_CONTRASTS_E52.md`) trùng F37:
- LV − fixed: −0.028 (E38: −0.031);
- IMM − LV: +0.032 (+0.036);
- IA − LV+ME: +0.001.
