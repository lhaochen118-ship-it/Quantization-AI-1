# 10 — Lộ trình nghiên cứu tiếp theo (xếp hạng theo giá trị / chi phí)

**Cập nhật 30/11 16:30.** Hạng 1–3 của bảng dưới đã làm ở W3 / W4:
- (1) emission AR đạt về NLL (H36); hubness không đạt (H37).
- (2) H35 đạt (F40).
- (3) VoI trên Oxford + SALAD: lan truyền đứng vững, nhưng tiêu chí VoI không đạt (F39).

Ba việc mới, giá trị cao nhất:

| Hạng | Hướng | Lý do | Thí nghiệm đầu tiên | Chi phí |
|---|---|---|---|---|
| 1' | Viết paper quanh H35 | Phương pháp chính đã có bằng chứng [V] | bảng chính từ E52; hình VoI từ E44 v2 | không cần tính toán |
| 2' | AR có reset khi quay lại / ngoài bản đồ | AR hại duy nhất ở G4 (KITTI, F41) | reset AR khi null-mass vượt ngưỡng chọn trên calibration; đăng ký trước, chạy trên KITTI + một dataset quay lại mới | CPU nhỏ (1 tài khoản, < 1 giờ) |
| 3' | Đường cong ngân sách VoI (0.33 / 0.5 / 0.66) theo descriptor | Tiêu chí chỉ trượt ở 0.33; cần biết từ ngân sách nào VoI ≥ 90 % | hậu kỳ từ dữ liệu W4, không cần GPU | CPU cục bộ, vài phút |

Bảng gốc (trước W3):

| Hạng | Hướng | Lý do (bằng chứng) | Thí nghiệm đầu tiên | Chi phí ước lượng |
|---|---|---|---|---|
| 1 | **Emission có cấu trúc phụ thuộc** | Oracle 2×2: emission oracle xoá 83–99 % lỗi còn lại, transition oracle chỉ −3…83 % (F32). T1 đúng ở mức toàn cục (F31). IA (β_t theo heuristic) không có lợi | β_t = (1−ρ̂_t)/(1+ρ̂_t) với ρ̂_t ước lượng cục bộ (cửa sổ calibration); emission theo hiệu số điểm giữa top-k (chống aliasing) | CPU, 1 đợt kiểu W1 (~2 giờ, 5 tài khoản) |
| 2 | **H35: S4 + chặn M0**, khoá trước | S4 tốt nhất về NLL và R@1; chặn M0 tránh thua trên Oxford:alt; mỗi thứ chỉ thắng một nửa vấn đề | khoá quy tắc; tập xác nhận mới: Oxford traversal chưa dùng còn lại, Boreas 16–23, 4Seasons traversal khác | CPU, hậu kỳ phần lớn từ `calib_matrix.npz` + 1 đợt nhỏ cho dữ liệu mới |
| 3 | **VoI hình học trên dữ liệu mới** | ứng viên mới chính (F33) nhưng chỉ 5 dataset NetVLAD | k09 cho Oxford (cần dataset ảnh khớp tên), descriptor mạnh (SALAD) để xem lợi ích còn không | 1 phiên L4x4 (~20 phút, 1–2 GPU-giờ) + CPU |
| 4 | Xử lý quay lại / ngoài bản đồ (KITTI) | dataset duy nhất HMM không có lợi | null state có prior theo khoảng cách đến node gần nhất; phát hiện vòng lặp | CPU nhỏ |
| 5 | Bộ chọn với calibration ít sequence | A55: one-SE suy biến với 1–3 sequence | bootstrap theo khối con trong calibration + prior thứ bậc giữa dataset | CPU, hậu kỳ |
| 6 | H24a / H24b (tách quan sát tức thời và tính bền; độ trễ sau khi dừng) | câu hỏi 3–4 mới trả lời ở mức họ | lưu thêm kết quả test theo cấu hình IMM (stay = 0 so với > 0) | CPU nhỏ |

## Không nên làm tiếp

- Mở rộng lưới tham số chuyển động: transition không phải nút thắt.
- Thêm họ mô hình vào bộ chọn cứng: độ ổn định đã thấp.
- Dự đoán chế độ bằng đặc trưng calibration đơn giản (H27 bác bỏ). Nếu làm lại thì cần đặc trưng khác hẳn.

## Nguyên tắc vận hành (giữ nguyên)

- PROTOCOL khoá trước mỗi đợt.
- Một đợt là một commit.
- Kiểm đếm số job bằng số dòng và so byte khi gộp.
- Ít tài khoản nhất trong phạm vi 5 % makespan tốt nhất (D16).
- GPU chỉ cho trích xuất đặc trưng / hình học.
