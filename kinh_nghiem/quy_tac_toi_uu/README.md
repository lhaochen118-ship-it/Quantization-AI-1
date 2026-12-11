# Quy tắc tối ưu (bắt buộc, áp dụng TRƯỚC mỗi lần chạy)

> **Bản GỘP cho Quantization-AI-1 (11/12/2026).** Lấy bản đầy đủ nhất (nhánh `17`, có T8–T10); nhánh `claude/adoring-knuth-kq9at3` và `claude/focused-sagan-wln53f` chỉ có T1–T7; `gpu-tier-quant` có T1–T7 với tên tài khoản thật (nay đã ẩn danh). Lịch sử: cuối file. Đường dẫn `experiments/...`, `handoff/...` là của repo cũ.
> Do chủ dự án đặt ra ngày 10/12/2026. Áp dụng cho mọi agent và mọi khung chat.
> Cách làm cụ thể cho từng quy tắc: [`CHECKLIST.md`](CHECKLIST.md).
> Quy tắc vận hành GPU/CPU/tài khoản: [`../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md).

| # | Quy tắc | Khi nào |
|---|---|---|
| T1 | **Giảm 50% số token Claude Agent dùng mà không giảm chất lượng nghiên cứu.** Luôn nghĩ phương án trước khi làm. | Trước mỗi lần chạy, mỗi phiên làm việc |
| T2 | **Code phải tối ưu nhất có thể.** Kiểm tra kỹ trước khi chạy, không để sót chỗ nào chưa tối ưu. | Trước mỗi lần chạy code |
| T3 | **Code phải chính xác tuyệt đối,** không có lỗi nào. | Trước mỗi lần chạy code |
| T4 | **Tối ưu triệt để số giờ chạy CPU và GPU.** Nghĩ mọi phương án để giảm tối đa thời gian chạy mà vẫn giữ gần như nguyên vẹn độ chính xác và chất lượng nghiên cứu. | Trước mỗi lần đẩy commit session (Kaggle) |
| T5 | **Lưu mọi dataset và kết quả tái sử dụng được thành Kaggle dataset public** trên `acc66`, nếu tài khoản này bận thì dùng `acc99`. Tài khoản khác chỉ việc import về. | Ngay khi có dữ liệu hoặc kết quả dùng lại được |
| T6 | **Tận dụng hết slot miễn phí: mỗi tài khoản 2 phiên GPU và 5 phiên CPU cùng lúc** (40 tài khoản = 80 GPU + 200 CPU). Đẩy hết tác vụ lên CPU Kaggle. Chỉ tác vụ bắt buộc chạy trên CPU của Claude mới để lại cho CPU Claude. | Khi lập lịch |
| T7 | **Lấp đầy phiên CPU và GPU của một tài khoản trước,** hết chỗ mới chuyển sang tài khoản mới. | Khi gán tài khoản |
| T8 | **Thời gian của chủ dự án là quan trọng nhất, phải tối thiểu hoá.** Không bắt chủ dự án chờ: không kiểm tra định kỳ dày đặc (chỉ kích hoạt khi có job trả về), không hỏi điều tự quyết được, báo cáo ngắn. | Luôn luôn |
| T9 | **Chạy song song CPU Kaggle và GPU Kaggle.** Job nào CPU Kaggle chạy được thì đẩy lên CPU Kaggle cùng lúc với GPU; chỉ job không chạy được ở Kaggle mới dùng CPU local. | Khi lập lịch |
| T10 | **Không chờ hết đợt trước.** Khi một hoặc vài job đợt N đã đạt điều kiện (gate) thì đẩy ngay mọi job đợt N+1 tương ứng với chúng, không đợi các job còn lại của đợt N. | Ngay khi một job đạt gate |

Ghi chú khi áp dụng:
- **T1 và T4 không được đổi lấy chất lượng.** Nếu một cách tiết kiệm làm đổi kết luận khoa học thì không dùng. Ví dụ về những thứ không được làm: giảm seed dưới mức protocol yêu cầu, bỏ baseline, chọn biến thể trên tập test.
- **T3 không có nghĩa là bỏ qua bước kiểm thử để chạy nhanh hơn.** Mọi job phải qua test và smoke test trước khi lên Kaggle (xem CHECKLIST §T3).
- Nếu phát hiện cách làm mới tốt hơn, ghi vào [`../experience_good/`](../experience_good/README.md). Nếu mắc lỗi, ghi vào [`../experience_faults/`](../experience_faults/README.md).

## Lịch sử cập nhật

| Thời điểm | Thay đổi | Nhánh |
|---|---|---|
| 10/12/2026 (commit `b84a90d`) | Tạo T1–T7 theo yêu cầu chủ dự án; T5 ghi dataset vào `handoff/HANDOFF_WORK.md` §5 | `gpu-tier-quant` |
| 10/12/2026 (commit `d5c1cee`) | Bỏ ví dụ của hướng chỉ CPU (`direction_c/cq.py`); danh sách dataset chuyển sang `experiments/qlab_docs/HANDOFF.md` | `gpu-tier-quant` và sau |
| 11/12/2026 01:34 UTC (commit `ac3427c`, `23ae085`) | Ẩn danh tên tài khoản trong T5 và CHECKLIST (QL-A55) | `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f` |
| 11/12/2026 11:52 UTC (commit `a89773d`) | Thêm **T8** (thời gian chủ dự án quan trọng nhất), **T9** (CPU Kaggle song song GPU Kaggle), **T10** (không chờ hết đợt: job đạt gate thì đẩy ngay job đợt sau) | chỉ `17` |
