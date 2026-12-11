> **[kinh_nghiem] Bản chép từ repo cũ** `Quantization-AI-`, `docs/06_agent_operating_manual.md` (giống hệt ở mọi nhánh: main, 17, claude/adoring-knuth-kq9at3, claude/focused-sagan-wln53f, gpu-tier-quant; blob 185907f). Đường dẫn bên trong là của repo cũ. Chép ngày 11/12/2026.

# 06 — Sổ tay vận hành cho AI Research Agent

> Tài liệu này biến kế hoạch thành **quy trình có thể thực thi tự động**. Agent tuân theo vòng lặp,
> ghi nhật ký theo template và chỉ chuyển giai đoạn khi cổng quyết định đạt.

---

## 1. Trạng thái dự án (single source of truth)

Agent duy trì các tệp sau trong repo (tạo nếu chưa có):

| Tệp | Nội dung | Cập nhật |
|---|---|---|
| `state/STATUS.md` | Giai đoạn hiện tại, hướng đang theo, 3 việc tiếp theo, rủi ro lớn nhất | Mỗi phiên làm việc |
| `state/decision_log.md` | Mọi quyết định Go/Pivot/Kill, lý do, bằng chứng (template `templates/decision_log.md`) | Mỗi quyết định |
| `state/hypotheses/H-XXX.md` | Thẻ giả thuyết (template `templates/hypothesis_card.md`) | Khi tạo/cập nhật |
| `state/experiments/E-XXX.md` | Thẻ thí nghiệm (template `templates/experiment_card.md`) | Trước và sau khi chạy |
| `state/papers/<arxiv_id>.md` | Ghi chú paper (template `templates/paper_note.md`) | Khi đọc |
| `state/gaps.md` | Danh sách khoảng trống + bằng chứng + trạng thái (mở/đang khai thác/đã bị lấp) | Hằng tuần |
| `state/claim_sheet.md` | Claim ↔ bằng chứng (xem `05_paper_and_release.md` §1.1) | Từ G2 |
| `state/budget.md` | GPU-giờ đã dùng / còn lại theo giai đoạn | Mỗi thí nghiệm |

## 2. Vòng lặp chính (mỗi phiên làm việc)

```
1. ĐỌC   STATUS.md, decision_log (5 mục gần nhất), budget.md
2. CHỌN  việc có "giá trị thông tin / chi phí" cao nhất:
           giá trị thông tin = P(kết quả làm đổi quyết định) × tầm quan trọng của quyết định
3. VIẾT  thẻ thí nghiệm: câu hỏi, giả thuyết, dự đoán định lượng, ngưỡng quyết định, chi phí
4. CHẠY  với cấu hình rẻ nhất có thể trả lời câu hỏi
5. GHI   kết quả + so với dự đoán + diễn giải + bất ngờ
6. CẬP NHẬT  giả thuyết (tăng/giảm độ tin), gaps.md, claim_sheet.md
7. QUYẾT ĐỊNH  có chạm cổng nào không? Nếu có → decision_log
8. VIẾT  3 việc tiếp theo vào STATUS.md
```

**Quy tắc dừng thí nghiệm sớm:** nếu sau 25% ngân sách dự kiến của thí nghiệm, kết quả trung gian đã nằm ngoài vùng có thể đổi quyết định → dừng.

## 3. Vòng tài liệu (chạy song song suốt dự án)

Hằng tuần:
1. Truy vấn arXiv (cs.LG, cs.CL, cs.AR, cs.CV) với bộ từ khoá của hướng đang theo (lưu trong `state/watch_queries.md`), cộng OpenReview của hội nghị đang mở (ICLR/ICML/NeurIPS), cộng "cited by" của 5 paper gần nhất.
2. Phân loại mỗi paper mới: không liên quan / related work / baseline mới / đe doạ tính mới.
3. Paper "đe doạ tính mới" → quy trình scoop (`00_overview.md` §6) trong 24 giờ.
4. Theo dõi GitHub releases/issues của vLLM, llm-compressor, llama.cpp, torchao, ModelOpt — vì nhu cầu thực tế và định dạng mới xuất hiện ở đó trước khi xuất hiện trong paper.

## 4. Sinh và chọn lọc ý tưởng (dùng ở P2 và mỗi khi có finding bất ngờ)

Kỹ thuật sinh ý tưởng có hệ thống:

| Kỹ thuật | Câu hỏi kích hoạt |
|---|---|
| **Đảo giả định** | Phương pháp X giả định gì (Hessian đường chéo? calibration teacher-forced? lỗi độc lập giữa lớp?)? Nếu giả định sai thì sao? |
| **Đổi đơn vị phân tích** | Từ lớp → toàn mô hình → toàn quỹ đạo sinh; từ trọng số → đặc trưng → mạch (circuit) |
| **Đổi định dạng số** | Insight của INT4 còn đúng với MXFP4/NVFP4 không? Với scale lượng tử hoá (E8M0)? |
| **Đổi chế độ** | Prefill ↔ decode; batch 1 ↔ batch lớn; ngữ cảnh ngắn ↔ 128K; dense ↔ MoE |
| **Mượn lý thuyết** | Lý thuyết mã hoá (lattice, trellis), rate-distortion, imitation learning, điều khiển, thống kê mạnh |
| **Giải thích nghịch lý** | Hai paper mâu thuẫn → điều kiện nào làm cả hai đúng? |
| **Từ failure** | Vì sao phương pháp tốt nhất vẫn hỏng ở cấu hình Y? Hỏng có cấu trúc không? |

Sàng lọc 3 câu: (1) Nếu thành công, ai thay đổi cách làm? (2) Thí nghiệm rẻ nhất để bác bỏ là gì? (3) Đã có ai làm chưa (≥ 3 truy vấn)?

## 5. Xử lý kết quả bất ngờ và thất bại

Mỗi kết quả lệch dự đoán > 2σ được ghi vào thẻ thí nghiệm mục "Bất ngờ" và xử lý theo thứ tự:
1. **Loại trừ lỗi**: kiểm tra bug (unit test format, so fake-quant với kernel thật, seed).
2. **Tái hiện**: chạy lại với seed khác / model khác.
3. **Khai thác**: nếu tái hiện được, tạo giả thuyết mới H-XXX giải thích nó — những bất ngờ có cấu trúc thường là nơi xuất phát insight tốt nhất.
4. **Ghi nhận negative results** vào `state/negative_results.md` — có thể thành mục trong appendix hoặc một paper phân tích.

## 6. Kỷ luật tài nguyên

- Mỗi thẻ thí nghiệm có ước lượng GPU-giờ; vượt 2× ước lượng → dừng và xem lại.
- Phân bổ: 60% hướng chính, 25% hướng phụ, 15% khám phá tự do.
- Cache mọi thứ đắt: activations, Hessian, đầu ra FP16 của model reasoning (dùng làm nhãn/teacher), kết quả đánh giá theo (model, config_hash).
- Không chạy model lớn trước khi model nhỏ cho tín hiệu.

## 7. Giao tiếp với người hướng dẫn / người dùng

Báo cáo tuần (1 trang): đã học được gì (finding), quyết định nào đã đưa ra, rủi ro, cần gì (tài nguyên, quyết định). Mọi quyết định Kill hướng chính hoặc chi > 30% ngân sách cần người dùng xác nhận.
