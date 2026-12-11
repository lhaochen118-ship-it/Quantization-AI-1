# 00 — HƯỚNG DẪN ĐỌC (bàn giao phiên "HMM-Core Localization" cho khung chat mới)

> **Từ 29/11/2026, bộ bàn giao chuẩn theo Operations Plan §7.2 nằm ở `READ_ME_FIRST.md` + `handoff/` (PDF 1–3, Process/).** Thư mục `research/handoff_v4/` này là phụ lục chi tiết.

- **Phiên nguồn:** "HMM-Core Localization: định vị chuỗi ảnh lấy HMM làm lõi", 27–29/11/2026.
- **Repo:** `lhaochen118-ship-it/HMM-Develop`, nhánh **`hmm-core-localization`**. Nhánh cũ `claude/nice-fermi-l7bzd6` được giữ làm bản sao, cùng nội dung.
- **Thư mục bàn giao:** `research/handoff_v4/`.
- **Trạng thái lúc bàn giao (cập nhật 29/11 chiều):** không còn job GPU hay CPU nào đang chạy. Mọi kết quả đã nằm trong registry và đã push.

### Mới nhất (29/11), đọc kỹ trước khi lên kế hoạch chạy

1. **Hai tài liệu chiến lược bắt buộc:**
    - `research/reports/CHIEN_LUOC_CHIA_VIEC.md` (PDF "Chiến lược chia việc GPU-CPU-tài khoản"): chia việc giữa phiên GPU, phiên CPU và tài khoản, tầng C0–C10.
    - `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (PDF "Chiến lược tối ưu GPU L4 x4"): bên trong một phiên L4 x4, tầng T0–T10.
2. **Chính sách tài khoản (D16, quyết định của người dùng):**
    - CPU được dùng trên **mọi tài khoản đã cấp** (19 hiện có; người dùng có 30, cấp thêm khi cần), theo thứ tự ưu tiên **acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại**.
    - Chỉ dùng **ít tài khoản và ít phiên nhất** cần thiết. Không "spam".
    - GPU chỉ 5 tài khoản (D13). Kernel GPU được phép public.
3. **Công cụ:**
    - `research/sched/`: `plan.py` lập kế hoạch, `orchestrate.py` điều phối, chạy lại được sau khi container khởi động lại. Không chia việc bằng tay.
    - Mỗi phiên CPU = 4 vCPU, chạy *làn × tiến trình* = 4.
    - Job dài dùng `HMMLOC_PAR` (song song chính xác từng bit, E18 nhanh 3.1×).
4. **Dữ liệu:** `acc21/hmm-featbank-v4` **v2** (public, 341 file) gồm native NetVLAD/CosPlace, QUT/Brisbane, KITTI, SALAD, JIST. Từ đây không job nào bị ghim vào một tài khoản.
5. **Mô phỏng đợt chạy lại E18 + E37:** 4 tài khoản, 39 phiên, khoảng 65 phút, so với cách cũ 122 phiên, khoảng 120 phút. **Chưa chạy thật trên Kaggle** bằng bộ điều phối mới: đợt đầu nên nhỏ, để kiểm và để đo chi phí khởi động và RAM.

## 1. Thứ tự đọc (khoảng 40–60 phút cho một agent)

| # | File | Đọc để biết | Bắt buộc? |
|---|---|---|---|
| 1 | `AGENTS.md` (gốc repo) | quy tắc bằng chứng, nơi code, gate G0 | ✅ |
| 2 | `research/handoff_v4/01_TONG_QUAN.md` | bài toán, mô hình, giao thức, dữ liệu, trạng thái | ✅ |
| 3 | `research/handoff_v4/02_KET_QUA_TICH_CUC.md` | những gì đã chứng minh, kèm số và run_id | ✅ |
| 4 | `research/handoff_v4/03_KET_QUA_TIEU_CUC.md` | phần bị bác bỏ, trung tính, giới hạn, run vô hiệu | ✅ (**đừng bỏ qua**) |
| 5 | `research/handoff_v4/05_SUY_LUAN.md` | diễn giải cơ chế, bản đồ chế độ, ý tưởng, câu chuyện paper | ✅ |
| 6 | `research/handoff_v4/06_VAN_DE_MO_VA_DE_XUAT.md` | việc còn mở, kế hoạch đề xuất, quyết định cần người dùng | ✅ |
| 7 | `research/handoff_v4/04_THI_NGHIEM.md` | danh mục thí nghiệm, module, kernel, cách chạy lại | khi lên kế hoạch chạy |
| 8 | `research/handoff_v4/07_HA_TANG_VA_QUY_TAC.md` | code map, feature bank, tài khoản Kaggle, runner, quy tắc | khi chuẩn bị chạy |
| 9 | `research/handoff_v4/10_ALL_RESULTS.md` | **mọi** kết quả hiện hành (sinh từ registry) | tra cứu |

**Trước MỌI việc chia cho nhiều phiên hoặc tài khoản:** đọc `research/reports/CHIEN_LUOC_CHIA_VIEC.md` (dùng `research/sched/`). **Trước MỌI việc GPU:** đọc `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (chiến lược tối ưu L4 x4 chuẩn). **PDF yêu cầu, hướng dẫn, vận hành, tối ưu GPU:** xem mục lục `research/tai_lieu_goc/README.md`. Gồm Master Research Plan v2.0, Operations Plan v1.3, Hướng dẫn tận dụng GPU L4 x4, Engineering Lessons.

Tài liệu gốc nếu cần chi tiết:

- `research/FINDINGS.md` (F01–F28)
- `research/ISSUES.md` (A01–A36)
- `research/DECISIONS.md` (D01–D16)
- `research/HYPOTHESES.md`
- `research/PROTOCOL.md`
- `research/THEORY.md`
- `research/NOVELTY.md`
- `research/DATASETS.md`
- `research/MASTER_PLAN.md` (v3)
- `research/reports/ENGINEERING_LESSONS.md` (R1–R21)
- `research/reports/HUONG_DAN_L4x4.md`
- Bảng: `research/reports/{NEW_DATASETS_TABLE,OFFLINE_TABLE,NATIVE_RES_TABLE,RESULTS_TABLES,HOLM}.md`

## 2. Ký hiệu

- **Mức bằng chứng:**
    - [V] đã xác minh;
    - [S] được hỗ trợ (dev hoặc dữ liệu giới hạn);
    - [P] pilot hoặc tổng hợp;
    - [R] kết quả cũ được báo lại;
    - [H] giả thuyết;
    - [L] tài liệu.
- **Mã ID:**
    - F = finding;
    - A = issue / lỗi đã audit;
    - D = decision;
    - H = hypothesis;
    - R = quy tắc kỹ thuật;
    - E/B = thí nghiệm / baseline;
    - P, N, O = mục tích cực, tiêu cực, việc mở trong bộ file này.
- **Tên phương pháp:** single, seqslam, hmm_fixed, LV, LV+ME, LV+ME+IA, OURS (chọn trên calibration + fallback). Xem 01 §2.
- **Tên dataset viết tắt:** xem 01 §4. `_nat` là NetVLAD/CosPlace ở độ phân giải gốc.

## 3. Ba điều quan trọng nhất cần nhớ

1. **HMM gần như không thua ảnh đơn** (123/126 ô) và thường thắng SeqSLAM. Nhưng lợi ích phụ thuộc mạnh vào **chế độ dữ liệu**: rất lớn ở Nordland/QUT (thuận lợi), lớn ở dữ liệu thật có vận tốc thay đổi, nhỏ hoặc 0 ở MSLS và KITTI (05 §2).
2. **Thành phần vận tốc ẩn phụ thuộc chế độ**, nên bộ chọn trên calibration là một phần của phương pháp. Bộ chọn hiện tại có lỗ hổng (N8). Việc tiếp theo có giá trị nhất là bộ chọn v2 + IMM+ME, được khoá giao thức trước khi chạy (06 B).
3. **Quy tắc:**
   - không tune trên test;
   - mọi số liệu phải có run_id;
   - GPU chỉ dùng 5 tài khoản; CPU theo chính sách D16 (ưu tiên, tiết kiệm);
   - chia việc bằng `research/sched/`, không bằng tay;
   - token Kaggle không bao giờ vào repo.

## 4. Prompt mẫu để dán vào khung chat mới
```
Bạn tiếp tục dự án HMM-Core Localization (định vị chuỗi ảnh monocular, HMM là lõi).
Repo lhaochen118-ship-it/HMM-Develop. Hãy fetch nhánh hmm-core-localization (git fetch origin hmm-core-localization)
và đọc theo đúng thứ tự trong research/handoff_v4/00_HUONG_DAN_DOC.md (bắt buộc: AGENTS.md, 01, 02, 03, 05, 06,
và hai tài liệu chiến lược research/reports/CHIEN_LUOC_CHIA_VIEC.md + CHIEN_LUOC_TOI_UU_GPU_L4x4.md).
Chưa chạy bất kỳ job GPU/CPU nào. Sau khi đọc xong:
1) Tóm tắt trong 10 dòng: mô hình, kết quả tích cực chính, kết quả tiêu cực chính, việc còn mở.
2) Đề xuất kế hoạch chạy tiếp (theo 06 §B, có thể sửa), mỗi bước ghi: câu hỏi khoa học, tiêu chí thành công
   đặt TRƯỚC, dữ liệu, chi phí CPU/GPU, tài khoản dùng, rủi ro.
3) Liệt kê các quyết định cần tôi duyệt (06 §C) trước khi chạy.
Quy tắc: không tune trên test; mọi số phải có run_id; GPU chỉ 5 tài khoản (acc21, acc30, acc11,
acc25, acc22); CPU được dùng mọi tài khoản đã cấp theo thứ tự ưu tiên acc21 → acc30 → acc26 →
acc14 → acc15 → acc11 → còn lại, và chỉ dùng ÍT tài khoản/phiên nhất cần thiết (lập kế hoạch bằng
research/sched/plan.py, chạy bằng research/sched/orchestrate.py); token Kaggle tôi sẽ cung cấp riêng, không bao giờ commit.
```

## 5. Phiên mới cần chuẩn bị

- **Token Kaggle:** người dùng cung cấp `accounts.tsv` cho phiên mới (19 tài khoản; định dạng ở 07 §3). Phiên cũ giữ token trong scratchpad, và thư mục này **không** chuyển sang container mới.
- **Feature bank:** khoảng 19 GB trong container cũ; phiên mới phải tải lại (07 §2). Phần chỉ có ở phiên cũ (native, k13, k14, SALAD, JIST) đã được gom vào dataset public `acc21/hmm-featbank-v4` (v2).
- **Kiểm tra đầu tiên:** chạy `python3 tests/test_hmm_core.py` (G0), `python3 research/sched/test_sched.py`, `python3 kaggle/l4x4/test_extract_local.py`. Sau đó tái lập một ô để kiểm môi trường, ví dụ `python3 -m hmmloc.exp.e07_motionev qut-sb netvlad 0`; kết quả kỳ vọng single 0.225, OURS 0.825 (run 20261128-256).
