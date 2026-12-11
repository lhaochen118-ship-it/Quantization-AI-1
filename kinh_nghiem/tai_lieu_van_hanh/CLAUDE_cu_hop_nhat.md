> **[kinh_nghiem] Bản GỘP `CLAUDE.md` của repo cũ** (11/12/2026). Lấy bản đầy đủ nhất (nhánh `17`, blob `bdb7c82`, 34 dòng). Khác biệt: `claude/adoring-knuth-kq9at3` = `claude/focused-sagan-wln53f` (blob `9bed9a2`) thiếu dòng T8–T10; `gpu-tier-quant` (blob `b008101`) thiếu thêm dòng tra cứu V15–V16. Mọi nhánh đều ghi tên thật 2 tài khoản T4-only (nay ẩn danh `acc67`/`acc60`, QL-A55 (4)). `origin/main` không có file này.
> **Lưu ý:** dòng "Vòng GPU: RTX 5 lần × 15 phút → kiểm tra code → L4 …" đã LỖI THỜI — quy tắc hiện hành ở `../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` mục 0 (35 phút, không L4, đổi tài khoản sau 5 lần). Bảng tra cứu trỏ tới file của repo cũ; `positive_findings/`, `negative_findings/` không được chuyển (clean-room).

# CLAUDE.md — đọc trước khi làm bất cứ việc gì trong repo này

Repo nghiên cứu Quantization hướng tới NeurIPS, **chỉ giữ các hướng chạy GPU**. Các hướng chạy hoàn toàn bằng CPU (vector search query-aware, Tiered Waterfilling → c_Q, GPTQ = Babai) đã tách ra, do khung chat khác xử lý riêng. Bản đồ đầy đủ: [`README.md`](README.md). Tiếng Việt là ngôn ngữ làm việc.

## 1. Quy tắc bắt buộc (luôn áp dụng)
- **Vận hành Kaggle (GPU/CPU/tài khoản):** [`quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md).
  - Vòng GPU: RTX 5 lần × 15 phút → kiểm tra code → L4 5 lần × 15 phút → quay lại RTX.
  - `acc67` và `acc60` chỉ có T4 ×2. Job vừa T4 thì ưu tiên giao cho hai tài khoản này.
  - Mỗi tài khoản 2 GPU + 5 CPU. Lấp đầy từng tài khoản trước khi sang tài khoản khác.
- **Tối ưu token và giờ máy (T1–T7):** [`quy_tac_toi_uu/README.md`](quy_tac_toi_uu/README.md). Trước mỗi lần chạy phải tự kiểm theo [`quy_tac_toi_uu/CHECKLIST.md`](quy_tac_toi_uu/CHECKLIST.md).
- **Thời gian của chủ dự án là vàng (T8–T10):** tối thiểu hoá thời gian chờ của chủ dự án; chạy CPU Kaggle song song GPU Kaggle, CPU local chỉ cho job không chạy được trên Kaggle; job đợt N đạt gate thì đẩy ngay job đợt N+1 tương ứng, không chờ hết đợt N.
- **Token Kaggle không bao giờ ghi vào file, repo hay memory.** Repo đang **public**.
- Hỏi chủ dự án trước khi đổi hướng nghiên cứu, mở PR hoặc xoá dữ liệu.

## 2. Tra cứu nhanh (đọc chỉ mục trước, grep theo ID, không đọc cả file dài)
| Cần | Mở |
|---|---|
| Dòng thực nghiệm GPU V10–V14: giả thuyết, kết quả, việc tiếp | `experiments/qlab_docs/HANDOFF.md` |
| V15–V16 (mới nhất): chuyển giao + báo cáo | `experiments/qlab_docs/HANDOFF_V16.md`, `REPORT_V15_V16.md` |
| Lỗi đã mắc (không lặp lại) | `experience_faults/` (chỉ mục: README) |
| Cách làm hay đã chứng minh | `experience_good/` |
| Kết quả dương / âm theo hướng | `positive_findings/`, `negative_findings/` |
| Code và cách chạy | `experiments/README.md` |

Tra một ID: `grep -rn "QL-A18" experience_* positive_findings negative_findings`.

## 3. Tự cập nhật kinh nghiệm (bắt buộc)
Khi phát hiện lỗi mới, cách làm hay hơn, hoặc finding mới trong lúc làm, **tự bổ sung ngay** vào đúng file, theo định dạng trong README của thư mục đó:
- lỗi → `experience_faults/experiences_<chủ đề>.md`
- cách hay → `experience_good/experiences_<chủ đề>.md`
- kết quả → `positive_findings/` hoặc `negative_findings/`, file theo hướng nghiên cứu

Chủ đề: `code`, `GPU`, `CPU`, `accounts`, `threads` (chia luồng/chia việc), `kaggle_platform`, `data`, `research_method`, `process`.
Mỗi mục có ID duy nhất, nguồn và quy tắc rút ra. Không tạo bản sao ở nơi khác, chỉ trỏ tới bằng ID.
