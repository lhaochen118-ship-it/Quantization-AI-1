> **[kinh_nghiem] Bản chép từ repo cũ** `Quantization-AI-`, `templates/reviewer_checklist.md` (origin/main, giống mọi nhánh). Đường dẫn bên trong là của repo cũ. Chép ngày 11/12/2026.

# Checklist reviewer giả lập (chạy mỗi 2 tuần từ P3)

Mỗi vai (R1–R5, xem docs/05_paper_and_release.md §3) viết: Summary · Strengths · Weaknesses (đánh dấu fatal/major/minor) · Questions · Score (1–10) · Confidence (1–5).

## Câu hỏi bắt buộc
- [ ] Claim nào trong abstract chưa có bằng chứng trực tiếp?
- [ ] So sánh có ở cùng bits/weight hiệu dụng (tính cả scale/codebook/phần giữ precision cao)?
- [ ] Baseline mạnh nhất năm nay có mặt chưa? Có được tune công bằng không?
- [ ] Có reasoning dài / ngữ cảnh dài / MoE / model "khó" (Qwen) chưa?
- [ ] Có số đo trên kernel/phần cứng thật cho mọi claim hiệu năng chưa? Cả batch 1 và batch lớn?
- [ ] Có seed / khoảng tin cậy? Hiệu ứng có lớn hơn nhiễu?
- [ ] Giả định lý thuyết có được kiểm chứng thực nghiệm?
- [ ] Ablation có cho thấy mọi thành phần đều cần thiết?
- [ ] Failure cases có được báo cáo trung thực?
- [ ] Paper khác gì với 3 công trình gần nhất? Có thể bị gọi là "A + B" không?
- [ ] Chi phí lượng tử hoá (GPU-giờ, bộ nhớ) so với baseline?
- [ ] Code + checkpoint có tái lập được bảng chính trong ≤ 1 lệnh/bảng?

## Bảng hành động
| Weakness | Mức | Vai | Hành động | Thí nghiệm | Trạng thái |
|---|---|---|---|---|---|
