# 07 — Phân tích thất bại và kết quả âm

*Liệt kê đầy đủ các chỗ phương pháp không hoạt động, kể cả thất bại của chính quy trình nghiên cứu. Số liệu lấy từ
`PHASE_A_STATISTICAL_AUDIT.md`, `E38_SELECTOR_TABLE.md`, `FAMILY_CONTRASTS.md`, `04_GEOMETRIC_PROPAGATION.md`,
ISSUES A49–A56.*

## 1. Nơi HMM không có lợi hoặc gây hại

| Trường hợp | Số liệu | Cơ chế (giả thuyết) |
|---|---|---|
| **KITTI (quay lại / ngoài bản đồ, G4)** | S4 − ảnh đơn −0.004 [−0.018, +0.011]; S3 thua ảnh đơn với SALAD (−0.004) và MegaLoc (−0.011, ô duy nhất có điểm ước lượng < −0.005); offline thua SeqSLAM căn giữa ở SALAD / MegaLoc | giả định "đi dọc một tuyến" bị vi phạm khi xe quay lại hoặc rời bản đồ; null state / leak chỉ giảm nhẹ |
| **Traversal Oxford chưa thấy, descriptor mạnh (E49)** | v1: SALAD 0.961, MegaLoc 0.936 so với ảnh đơn 0.980 / 0.981; CosPlace 0.892 so với 0.957 | descriptor gần trần, nên mỗi lỗi của chuyển động (vận tốc khác hẳn calibration) chỉ có thể làm hại. S3 chọn M0 (bằng ảnh đơn) cho SALAD / MegaLoc nhưng chọn LV cho CosPlace (−0.006) |
| **MSLS + DINOv2** | ảnh đơn 0.400 (cph) / 0.323 (sf); S3 = M0; S4 thấp hơn (0.388 / 0.298) | đồ thị không gian rời rạc, sequence ngắn, emission yếu. HMM không thêm thông tin; trộn mềm còn làm loãng |
| **Chế độ MSLS (G2) nói chung** | HMM chỉ sửa 8 % lỗi ảnh đơn; S4 − SeqSLAM không khác biệt | thiếu liên tục thời gian dày |
| **SeqSLAM căn giữa (offline) trên descriptor mạnh** | 9 ô thua có ý nghĩa (CMU CosPlace / SALAD / MegaLoc, RobotCar SeqVLAD, 4Seasons-3 MegaLoc, KITTI, Brisbane) | cửa sổ đối xứng dùng tương lai nhiều hơn lag-h của HMM |

## 2. Thành phần mô hình không hoạt động

| Thành phần | Kết quả | Trạng thái |
|---|---|---|
| LV (vận tốc ẩn kề, dính) đứng một mình | −0.031 so với fixed, xấu hơn trên 15/21 dataset | **bác bỏ** như mặc định; chỉ dùng trong IMM / LV+ME |
| Mode "kernel rộng" trong IMM (IMMB, H25) | −0.004 so với IMM; đạt điều kiện ở 44 % ô (cần 90 %) | **bác bỏ** |
| IA (β_t theo thông tin) | +0.001 [−0.003, +0.004] so với LV+ME | **không có lợi độc lập** về R@1 |
| Công thức β = 1/VIF (H6b) | đúng 4/8 | bác bỏ (thay bằng T1: β∞ = (1−ρ)/(1+ρ), 7/9 dataset) |
| Đặc trưng chế độ dự đoán họ (H27) | LODO 0.38 < đa số 0.50 | **bác bỏ** |
| Kernel theo mét bất biến mật độ bản đồ (H33) | tham số bất biến, nhưng lợi ích giảm khi giãn ×4 | bác bỏ phần "lợi ích không đổi" |
| LLR hình học có điều kiện chống bằng chứng sai (H31) | giảm CW@0.9 30–38 % (RobotCar), gần như 0 trên CMU (cần ≥ 50 %) | **không đạt** |

## 3. Bộ chọn v2

- **S3 không hơn v1** (đối chiếu chính không có ý nghĩa) và trượt cả 5 tiêu chí B6 (`02_METHOD_SELECTOR_V2.md`).
- Nguyên nhân 1 (A55): one-SE với SE gom theo sequence suy biến khi calibration có 1–3 sequence.
    - 1 sequence: luôn chọn M0, độ ổn định 1.00 giả tạo.
    - Đây là 35/140 ô.
- Nguyên nhân 2: chọn cứng không ổn định. Chỉ 66.7 % ô có họ trội ≥ 0.7.
- **S4 trong G0** (đồng bộ, Nordland / QUT / St Lucia): NLL tệ hơn S3 trên 5/5 dataset (St Lucia gấp 2.0 lần S1). Khi
  một họ gần hoàn hảo, trộn tuyến tính vẫn giữ trọng số cho họ yếu, nên xác suất của frame đúng bị cắt bớt.

## 4. Hình học (Phase D)

- Độ phủ ứng viên H5 thấp trên RobotCar / CMU (43 % / 33 %), vì ứng viên k09 sinh từ cấu hình HMM cũ. Đã sửa ở W4: độ phủ 84–100 %.
- **VoI không đạt tiêu chí đặt trước** (W4, 12 ô): chỉ 5/12 ô giữ ≥ 90 % lợi ích dày ở 1/3 ngân sách. Tệ nhất là 4Seasons 3 NetVLAD (68 %) và RobotCar SALAD (50 %, nhưng lợi ích dày ở đó chỉ +0.002).
- Nhánh "clip" của LLR không có tác dụng với kiểu tấn công đã thử, nên đã loại khỏi kết luận.
- Thiết kế tiêm ban đầu dùng một thang mức cho mọi biến thể. Lỗi tự phát hiện, đã sửa (E44 chạy lại, run 520–524).
- Chưa có k09 cho MSLS. Oxford đã có ở W4.

## 5. Thất bại của quy trình (đã sửa, ghi lại để không lặp lại)

| ID | Lỗi | Hậu quả | Phát hiện |
|---|---|---|---|
| A49 | ECE bỏ sót frame có độ tin cậy > 1 (float32) | mọi ECE cũ hơi thấp | rà code độc lập trước W1b |
| A51 | cross-fit chia khúc của cùng traversal vào nhiều fold | ước lượng OOF lạc quan | rà code độc lập |
| A52 | cache kernel theo `id()` | E48 crash (W1 không bị ảnh hưởng) | khi chạy |
| A53 | gộp registry so với registry chính thay vì worktree | 6 009 dòng trùng (đã hoàn tác trước khi commit) | khi gộp, kiểm từng byte |
| A54 | 4/126 giá trị E18 cũ không tái lập trên code hiện tại | bảng cũ ở 4 ô là [R] | bản sao S1 |
| A55 | one-SE suy biến với ít sequence | S3 kém hơn kỳ vọng | phân tích W1 |
| A56 | DL meta với SE = 0 | gộp S3 − S1 ra đúng 0 [0, 0] | phân tích W1 |

Bài học:
- Mọi bước gộp đều có kiểm đếm (số job = số dòng) và so từng byte với output gốc.
- Mọi quy tắc thống kê phải thử trên trường hợp biên: 1 nhóm, SE = 0.

## 6. PROTOCOL v3 (W3)

- **Hubness (H37 = H9):** không có lợi gộp. Chỉ có ích trên đồ thị không gian (G2, 2 dataset). Ở G0 / G1 NLL hơi tệ hơn (+0.014 / +0.013).
- **AR một mình:** hại trên quay lại / ngoài bản đồ (KITTI: NLL +0.268, R@1 −0.009). Ở đó điểm liên tiếp không phải quá trình AR trơn, vì vòng lặp làm ngắt chuỗi.
- **Bộ chọn cứng S3v3** dù đã sửa A55 vẫn không hơn v1 về R@1 (+0.002, CI chứa 0). Giá trị nằm ở stacking và chặn M0.
- Các ô xác nhận Oxford:alt2 / Boreas 16–24 chỉ có 4–6 sequence test, nên chỉ kiểm được quy tắc điểm, không có CI theo cụm đúng nghĩa.
