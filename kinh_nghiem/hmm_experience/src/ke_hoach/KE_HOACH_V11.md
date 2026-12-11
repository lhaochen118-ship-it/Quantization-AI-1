# Kế hoạch V11 — triển khai 40 hướng của bản review "HMM A\* Research Review" (04/12/2026, ~17:10 UTC)

Nguồn: bản review 22 trang (CEI-HMM, 40 hướng, lộ trình W0–W5, protocol G0 / G-method / G-zero). Kế hoạch này nối tiếp
`ke_hoach/KE_HOACH_V10.md`. Luật quyết định của mọi pilot được khoá trong `research/PROTOCOL.md` trước khi chạy
(addendum C, D, D-ext, D-ms, E). Dừng cứng 23:50 UTC (6:50 VN); quota GPU reset 7:00 VN.

## 1. Nguyên tắc tốc độ (không đổi độ chính xác)

1. **Mọi phép tính lên Kaggle.** Container local (4 vCPU) chỉ để viết code, chạy test G0 và kiểm thử ≤ 2 ô (D36).
2. **Một job = một (ô, nhánh, fold)**, một tiến trình E53 riêng. Không có trạng thái chung, nên chạy song song không đổi
   kết quả. Bit-identity đã kiểm: nhánh single của V10 trùng V9-4 (R@1 bằng nhau; NLL lệch 1e-7 tương đối, A66).
3. **Lập lịch:** `plan.py --eps 0 --l4`. Ô nặng (boreas:all, oxford, msls, nhánh or2 / or3 nhân đôi / ba bản đồ) lên VM
   48 vCPU của phiên L4×4; ô nhẹ lên phiên CPU 4 vCPU. `orchestrate.py` tự gắn lại phiên khi container khởi động lại.
4. **Ô chậm:** sau 2× thời gian dự báo thì nhân bản lên tài khoản khác (D33: bản về trước thắng; đã làm với v10a2).
5. **Nối stage tự động:** stage 2 chỉ dựa trên file kết quả của stage 1 (monitor + script), không chờ người.
6. **Dữ liệu mount public** (D37); kernel GPU public để phiên CPU mount output.

## 2. Tài nguyên và chia tài khoản

| Tài nguyên | Số lượng | Dùng cho |
|---|---|---|
| 30 tài khoản × 5 phiên CPU (4 vCPU, 30 GB) | 150 phiên đồng thời | ô nhẹ / vừa của mọi pilot |
| 29 tài khoản × 2 phiên GPU (acc29 chỉ có T4×2) | 58 phiên | (a) trích descriptor; (b) VM 48 vCPU cho ô CPU nặng |
| Container local | 4 vCPU | code, test, ≤ 2 ô kiểm, chấm điểm |
| Agent | tối đa 2 | tôi (CPU waves + chấm) và 1 agent GPU (trích descriptor) |

Thứ tự ưu tiên tài khoản CPU: acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại (D16).
acc21 và acc30 đã chạm trần GPU 30 h / tuần: chỉ dùng CPU.

**Chính sách GPU (bắt buộc, `research/sched/gpu_dispatch.py`):**
1. RTX PRO 6000. Nếu sau 10 phút chưa có output thì huỷ và đẩy lại; tối đa 3 lần.
2. L4×4 (sau khi kiểm GPU dùng được). Cùng luật 10 phút × 3 lần.
3. T4×2.
4. **GPU trống thì đẩy việc vào ngay:** hàng đợi GPU luôn có việc kế tiếp (trích thêm dataset / descriptor). Khi hết việc
   trích, slot GPU được dùng làm VM 48 vCPU cho các ô CPU nặng.

## 3. Ánh xạ 40 hướng → đợt chạy đêm nay

| Đợt | Hướng (số trong review) | Nội dung | Nơi chạy | Job | Ước tính wall |
|---|---|---|---|---|---|
| W0 audit | 33 (phần đã có), 36, 37 | Chấm V10-A/B (or2, zl) theo addendum C; F66 / V9-9 đã cập nhật | local, chấm | — | khi đủ kết quả |
| W0' | 01/02 ở dạng tối thiểu | V10-C (OR / AND 2 descriptor, 25 dataset), V10-A2/A3 (sticky, K=3), V10-ms (đa tỉ lệ) | Kaggle CPU + L4 VM | ~650 | 1,5–3 h (đang chạy) |
| **W1 triage** | **04, 07 (bảng can thiệp), 25** | **Can thiệp kiểm soát:** nhân bản kênh (AND / OR với chính nó, k = 2), kênh ngẫu nhiên độc lập (AND / OR với nhiễu). Kiểm "PoE nhạy với bản sao, OR bất biến" và "tương quan thấp không tự tạo gain" | Kaggle CPU | ~260 | 1 h |
| W1 | 21 | Map-only leave-experience-out: zl với lượt B thứ 2 (độ trôi của hiệu chỉnh 0 nhãn) | Kaggle CPU | ~50 | 1 h |
| W2 CEI | 01, 05 | Residual có shrinkage: AND với trọng số kênh B học trên fitting rows, co về 0 (khi W1 cho thấy AND nhạy bản sao) | Kaggle CPU | ~100 | sau W1 |
| W4 GPU | 18, 40 (một phần), A8 | Kênh đa tỉ lệ / đa crop: megaloc518, salad518, megaloc224 trên 11 dataset → V10-ms | GPU RTX → L4 → T4 | 11 dataset × 3 | 3–5 h (đang chạy) |
| Để sau (cần nhiều ngày code / dữ liệu) | 06–16, 17, 19–20, 22–24, 26–32, 34–35, 38–40 | Xem §4 | — | — | — |

Tổng đêm nay: khoảng 1 000 job CPU, khoảng 40–60 phiên GPU; wall dự kiến tới khoảng 22:30 UTC, rồi chấm và báo cáo trước
23:50 UTC.

## 4. Các hướng chưa chạy đêm nay (lý do + điều kiện)

| Hướng | Lý do hoãn | Làm khi |
|---|---|---|
| 03, 08, 11, 13, 30 (atlas, map-conflict, wrong-path, support-rescue, false-lock) | Cần posterior / dự đoán từng frame; E53 hiện chỉ trả tổng hợp. Cần thêm một lớp xuất `frames.npz` từ E53 (không đổi kết quả) | Phiên kế tiếp; xuất frames trong đợt W1b |
| 06, 07, 09, 10, 12, 14–16 | Thay đổi mô hình chuyển tiếp / trạng thái: cần code + test dense tham chiếu (A72) | Sau W1 nếu chẩn đoán chỉ ra support / recovery là nút thắt |
| 17, 19, 20 (hình học / patch có mục tiêu, GPU) | P10 infra có sẵn nhưng cần chọn cặp giả thuyết cạnh tranh từ posterior (cần frames) | Sau 13 |
| 22–24, 26–29, 31–32, 34–35, 38 | Phân tích / lý thuyết, CPU nhẹ | Phiên viết bài |
| 39 G5 | Phải khoá phương pháp trước; chưa có thành phần nào qua cổng | Khi một nhánh W0'/W2 GO |

## 5. Luật quyết định (tóm tắt; bản đầy đủ trong PROTOCOL)

- Pilot nhánh mới: GO iff Δ > 0 trên ≥ ⌈2n/3⌉ ô và không ô nào < −0,005 (giống V9-4 / V10).
- Hiệu chỉnh 0 nhãn: không thua (Δ ≥ −0,005) trên ≥ 2/3 ô và trung bình ≥ −0,005.
- Can thiệp (W1, addendum E): dự đoán viết trước. Bản sao: |Δ| ≤ 0,002 với OR (bất biến), AND có thể lệch. Kênh ngẫu
  nhiên: Δ ≤ +0,002 trên ≥ 2/3 ô (không tạo gain). Sai dự đoán thì ghi là finding, không sửa ngưỡng.
- Không đọc kết quả dở dang; mỗi job lỗi chạy lại y hệt một lần.
