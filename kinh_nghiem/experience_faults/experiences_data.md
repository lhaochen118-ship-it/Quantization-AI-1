# Lỗi đã mắc — Dữ liệu, dataset, cache, provenance, tái sử dụng

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 21 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (6 mục)

### CQ-7 — Kết quả thô hướng C chỉ nằm trên container của thread C
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3 "Hướng C" · 10/12/2026
- **Chuyện gì xảy ra:** Thư mục `results/` thô chưa có trong nhánh (nằm ở container của thread C), nên phải pull lại đủ cả 4 đợt (`launch.py pull jobs_w1..w4.json`) thì `analyze.py` mới sinh lại toàn bộ báo cáo.
- **Nguyên nhân:** Kết quả thô không được lưu vào nơi bền vững dùng chung.
- **Quy tắc:** Kết quả thô cần cho báo cáo phải nằm ở nơi sống sót qua đổi container (repo/thư mục dự án chung/Kaggle output) và có lệnh tái thu được ghi trong handoff.

### HMMREF-R21 — Run trên Kaggle mang `git_commit = "nogit"` (195 run)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R21 · 29/11/2026
- **Chuyện gì xảy ra:** 195 run chạy trên Kaggle ghi `git_commit = "nogit"` vì kernel không có git và bước merge không thay.
- **Quy tắc:** Runner ghi `build_commit` + `code_sha` lúc build; merge ghi vào run (A36 của HMM).

### QL-A28 — Trộn dòng kết quả của 2 lần chạy khác cấu hình trong cùng một ô
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A28
- **Chuyện gì xảy ra:** Job T4 gốc bị kill vẫn để lại kết quả của worker sống sót (Fisher ctx 512); bản `-rtx` dùng ctx 2048. `analyze.py` lấy tag gặp trước → ô W2g128 từng hiện tier=145.6 (T4) thay vì 104.0 (RTX), đổi kết luận thắng/thua. Sửa: xử lý job `-rtx` trước, mỗi phương pháp trong một ô đến từ một lần chạy nhất quán. Watcher bỏ sót COMPLETE của job `-rtx` (regex) → đã sửa.
- **Nguyên nhân:** Thứ tự ưu tiên khi gộp phụ thuộc thứ tự liệt kê file.
- **Quy tắc:** Khi gộp supplement, thứ tự ưu tiên phải tường minh và ghi chú. Mọi hậu tố job mới phải được thêm vào regex watcher.

### QL-B8 — Trace on-policy của 2 worker forq khác nhau do GPU không tất định
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B8 · 07/12/2026
- **Chuyện gì xảy ra:** Hiệu chỉnh của các run trong các worker khác nhau dùng trace hơi khác. Đã ghi sha256 trace vào `calib_info.json` theo worker.
- **Quy tắc:** Sinh trace một lần rồi dùng chung; ghi sha256 của dữ liệu hiệu chỉnh vào provenance.

### VQ-2 — Tràn int32 khi đọc file `.fbin` > 2 GB
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.1; `experiments/vector_search/kaggle/MANIFEST.md` · 10/12/2026
- **Chuyện gì xảy ra:** Kernel `qvs-e2-dbp-b*` v2 lỗi int32 overflow khi đọc file > 2 GB (DBpedia OpenAI-1536, 890K base); đã sửa trong `qvs/core.py` (`read_fbin` đổi header int32 sang `int` Python trước khi tính kích thước) + test; chạy lại lần 3.
- **Nguyên nhân:** Header `.fbin` (int32 n, int32 d) giữ kiểu `np.int32` khi nhân ra số byte.
- **Quy tắc:** Ép giá trị đọc từ header nhị phân sang int Python (64-bit) trước khi tính offset/kích thước; test với file > 2 GB hoặc kích thước giả lập lớn.

### VQ-6 — File query MSMARCO đã tải chỉ nằm trên đĩa container cũ
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3 bảng hướng B · 10/12/2026
- **Chuyện gì xảy ra:** `msm_queries_0.npy`, `msm_queries_0_ids.txt` (kernel encode query, đã xong) phải tải lại vì bản đã tải chỉ nằm trên đĩa container cũ.
- **Quy tắc:** Coi đĩa container là tạm; sau khi tải dữ liệu quan trọng, lưu vào nơi bền vững (dataset Kaggle/thư mục dự án chung) hoặc ghi rõ cách tải lại.

## Kế thừa từ HMM-Develop — vận hành (10 mục)

### HMM-GAP-6 — (HMM→qlab) Thu kết quả không an toàn: output cắt âm thầm, đầy đĩa, trộn lần lỗi với lần thành công, state trong `/tmp`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 6 (L15, L41, L88, L91); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** Các rủi ro: output bị cắt âm thầm, đầy đĩa, `download()` trộn lần lỗi với lần thành công, state nằm trong `/tmp`.
- **Quy tắc:** `verify_download` + `--file-pattern`, kiểm `disk_usage`, thư mục theo attempt, `QLAB_WORK` bền. Trạng thái qlab (README 2026-12-08): **GAP** (`verify_download`, thư mục theo lần thử, state bền).

### HMM-OPS-24 — (HMM) Tải file lớn từ HF có thể bị cắt
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L24; HANDOFF_V9 §0.3.7
- **Chuyện gì xảy ra:** File lớn tải từ HF bị cắt; SHA-256 trong manifest bắt được.
- **Quy tắc:** Mọi asset tải về phải có revision + sha256 trong manifest. qlab: ĐÃ CÓ (`assets_kernel.py`).

### HMM-OPS-41 — (HMM) Đầy đĩa làm orchestrator chết và output bị cắt âm thầm
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L41; ISSUES A80, A97
- **Chuyện gì xảy ra:** A80: đĩa 100%, output và một file nguồn bị cắt. A97: 46 GB staging, 10/13 orchestrator chết, 132 output bị cắt.
- **Quy tắc:** qlab: GAP — mỗi vòng `main()`: `shutil.disk_usage(RESULTS).free < 5 GB` → `ev("DISK_LOW")`, ngừng `download()`; `< 2 GB` → ngừng push; `download()` ghi vào `d + ".part"` rồi `os.replace`; xoá `WORK/k_*` sau push thành công.

### HMM-OPS-42 — (HMM) Ghi đồng thời vào một jsonl chung làm mất dòng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L42; ISSUES A91c
- **Chuyện gì xảy ra:** Dòng w9f1 biến mất khỏi `runs.jsonl`.
- **Quy tắc:** Mọi append jsonl chung từ nhiều tiến trình/thread dùng `fcntl.flock`. qlab: GAP nhỏ (`events.log` đã có `lock`; ledger mới và jsonl tổng hợp của `analyze.py` cần thêm).

### HMM-OPS-69 — (HMM) 195 dòng kết quả `nogit`: thiếu định danh code
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L69; ISSUES A36; `kaggle/cpu/build_cpu.py` (`code_identity()`); `research/merge_remote_runs.py`
- **Chuyện gì xảy ra:** 195 dòng không truy được commit.
- **Quy tắc:** Nhúng `build_commit` (git short + dirty) và `code_sha` lúc build, ghi vào mỗi dòng kết quả. qlab: GAP — `build_jobs.write_kernel` thay `__RELEASE__` bằng nội dung `RELEASE_OK` + `git rev-parse --short HEAD` (+ `-dirty`), gán `PROV["release"]`; ghi cả vào `orchestrator_meta.json`.

### HMM-OPS-77 — (HMM) Bộ lọc đường dẫn quá rộng làm nhiễm dữ liệu
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L77; ISSUES A95
- **Chuyện gì xảy ra:** `/stereo_centre` khớp cả `segmentation_masks_small/...`; row cosine 0.04.
- **Quy tắc:** Kiểm sanity định lượng so với bản tham chiếu. qlab: ĐÃ CÓ một phần (manifest sha256); thêm header kiểm `config.json` của model đã nạp (`_name_or_path`, `num_hidden_layers`) khớp manifest.

### HMM-OPS-78 — (HMM) Đếm từ giả định thay vì từ dữ liệu
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L78; ISSUES A90
- **Chuyện gì xảy ra:** Giả định 2 fold, nhưng brisbane có 3.
- **Quy tắc:** Đếm từ dữ liệu; ví dụ qlab: số layer/số ma trận lấy từ model, không hardcode.

### HMM-OPS-82 — (HMM) Gửi registry kèm kernel gây gộp trùng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L82; ISSUES A71, A53; `research/merge_remote_runs.py`
- **Chuyện gì xảy ra:** Payload chứa registry làm script quá lớn (A71) và dòng gộp trùng (A53).
- **Quy tắc:** Gửi registry RỖNG; kernel chỉ ghi dòng của nó; merge cấp id mới. qlab: N/A (không gửi registry).

### HMM-OPS-85 — (HMM) Gộp không idempotent: 6 009 dòng trùng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L85; ISSUES A53; `research/merge_remote_runs.py`; `import_worktree.py`
- **Chuyện gì xảy ra:** 6 009 dòng gộp trùng.
- **Quy tắc:** Marker `.merged`; khoá gộp là (remote id, timestamp, ô), không phải tên kernel. qlab: MỘT PHẦN (mỗi job một thư mục); xem HMM-OPS-88.

### HMM-OPS-87 — (HMM) Không kiểm sau khi gộp: job ok thiếu dòng kết quả
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L87; PDF2 §4 bước 6; ISSUES A80, A89
- **Chuyện gì xảy ra:** Output bị cắt/thiếu không bị phát hiện khi gộp (A80, A89).
- **Quy tắc:** Kiểm số dòng, ô trùng, `git_commit`; mọi job ok phải có dòng. qlab: GAP — `analyze.py --check`: mỗi job DONE đủ dòng cho mọi biến thể, không (job, biến thể) trùng, mọi dòng có `PROV.release`.

## Kế thừa từ HMM-Develop — phương pháp (3 mục)

### HMM-M-1G-7 — Run thiếu provenance (git_commit = nogit) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L46 (A36)
- **Chuyện gì xảy ra:** HMM A36: 195 run có `git_commit = nogit`. Quant: run V10 cũ không có code_sha.
- **Quy tắc:** Ghi rõ provenance thiếu khi trích dẫn: gắn `[R]` khi đưa vào paper hoặc chạy lại.

### HMM-M-1G-8 — Output bị nhiễm lẫn vào kết quả (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L47 (A95 quarantine)
- **Chuyện gì xảy ra:** HMM A95 phải cách ly output bị nhiễm. Quant: THIẾU cơ chế.
- **Quy tắc:** Run OOM giữa chừng hoặc chạy với code đã sửa giữa wave → chuyển vào `results/_quarantine/`.

### HMM-MGAP-8 — Quant thiếu registry, overlay, code_sha, consolidation check, R0 (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 8 — mức *Vừa*
- **Chuyện gì xảy ra:** Kết quả Quant chưa có registry chung với code_sha/status, chưa overlay, chưa kiểm hợp nhất, chưa tái lập R0.
- **Quy tắc:** Bổ sung theo HMM-M-1G-1, HMM-M-1G-2, HMM-M-1G-5, HMM-M-1G-6, HMM-M-1G-7.

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (2 mục)

### QL-A64 — V17 `fisher_alt.pt` chứa 30 estimator → 53 MB (Q1.7B), vượt 100 MB với 8B: push GitHub sẽ bị chặn
- **Nguồn:** V17, 11/12/2026, push commit `8d755be` (cảnh báo GH001, file 53,16 MB).
- **Quy tắc:** file kết quả có kích thước tăng theo (số estimator × số hàng) không vào git. `results/v17-*/fisher_alt.pt` được gitignore; tính lại được từ `fisher_seqZ__*.pt` (cũng gitignore, giữ trên Kaggle output). Trước mỗi commit: `find experiments/results -size +40M -newer <mốc>` phải rỗng hoặc nằm trong gitignore.
- _Có ở nhánh: 17._

### QL-A66 — Llama-3 chỉ cho 252 window C4 (không phải 256): bộ lọc `len >= 256` bỏ lặng lẽ cả 6 ô Llama-8B khỏi E03
- **Nguồn:** V17, `analyze_v17.py`, 11/12/2026 10:45 UTC. File `nll_*.pt` của `v17-*-l8-*` có 252 phần tử C4 (tokenizer Llama-3 nén tốt hơn nên tập C4-val cố định cho ít window 2048 token hơn). Bảng E03 thiếu L8 mà không có cảnh báo.
- **Quy tắc:** không hard-code số window; lấy n = min độ dài chung, B = [128, n), ghi n vào kết quả. Sau mỗi lần phân tích, đếm số ô trong bảng so với số job DONE; thiếu ô thì dừng lại tìm lý do. Lệch protocol (B của Llama có 124 window) phải ghi vào kết quả.
- **Tái phạm QL-A64 (11/12/2026 11:50 UTC):** job T4 ×2 ghi kết quả vào `results/<job>/w0/`, `w1/`; mẫu `results/v17-*/fisher_alt.pt` chỉ khớp một cấp nên 4 file ~45 MB của L32 bị commit và đẩy lên (GitHub chỉ cảnh báo). Đã đổi mẫu thành `results/v17-*/**/fisher_alt.pt` và gỡ khỏi index (không viết lại lịch sử). **Quy tắc:** mẫu gitignore cho file lớn luôn dùng `**/`; kiểm tra kích thước phải chạy **trước** `git commit`, và có file BIG thì dừng commit.
- _Có ở nhánh: 17._
