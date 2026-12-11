# Cách làm hay — Cơ chế nền tảng Kaggle: metadata, API, rate limit, logs, dataset, offline

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 15 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (7 mục)

### CQ-3 — Quy ước slug kernel và `launch.py` cho hướng C
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` "Code & dữ liệu"; `handoff/HANDOFF_WORK.md` §4.3 · 10/12/2026
- **Cách làm:** Kernel slug = `<owner>/cq-<tên job>` (tên job viết thường, ký tự lạ thành `-`, tối đa 50 ký tự). `launch.py` build/push/status/pull kernel, token qua env `KG_<account>`. Output mỗi kernel: `summary.json` (E2 có PPL), `layers.jsonl`, `arrays_L*.npz`, `DONE`; `analyze.py` đọc `results/<job>/` → `results/report.md`.
- **Quy tắc:** Đặt slug suy ra tất định từ tên job và có file `DONE` đánh dấu hoàn tất để công cụ thu kết quả tự động.

### HMMREF-Q8 — Upload dataset: hardlink, kiểm size, payload > 1 MB vào dataset
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 8
- **Cách làm:** Dùng hardlink (không symlink) khi upload dataset, kiểm size sau upload. Payload trên 1 MB đưa vào dataset.
- **Quy tắc:** Áp dụng mỗi lần tạo/cập nhật dataset.
- Xem thêm: HMMREF-R5, HMMREF-R6

### QL-A21 — Assets cho kernel offline (RTX/L4): 1 dataset public dùng chung
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A21
- **Cách làm:** Kernel competition-grant (RTX/L4) bắt buộc `enable_internet:false` nên model/dữ liệu/wheel phải có sẵn trong `/kaggle/input`. Như HMM `hmm-featbank-v4`: dựng thư mục assets 1 lần (`assets_kernel.py`, manifest có revision+sha256), upload `kaggle datasets create --dir-mode tar --public` lên 1 tài khoản; mọi kernel gắn `dataset_sources`, không cần copy kernel riêng mỗi tài khoản. Header kernel offline tìm `qlab_assets_manifest.json` dưới `/kaggle/input` (đệ quy), thiếu → exit 4; pip `--no-index --find-links wheels/` lỗi → exit 5 (không fallback chạy sai config). Model không có trong assets → orchestrator nhảy thẳng sang T4 (online), không phí 6 lần thử RTX/L4.
- **Quy tắc:** Kernel offline dùng một dataset assets có manifest, fail cứng bằng mã thoát riêng khi thiếu tài nguyên.
- Xem thêm: QL-A20, QL-A24, QL-A29 (model licence hạn chế dùng asset private)

### QL-CHK-5 — Probe accelerator thật khi đổi loại GPU
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 5
- **Cách làm:** Probe accelerator thật (`nvidia-smi -L`) nếu đổi loại GPU, rồi xoá probe.
- **Quy tắc:** Không đổi loại GPU mà không probe; xoá probe ngay sau khi đọc.
- Xem thêm: QL-B2, QL-B3

### QL-CHK-9 — Ngân sách lời gọi API; trạng thái "không rõ" không phá huỷ
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 9
- **Cách làm:** Bộ điều phối: số lời gọi API/phút ước tính < 20. Trạng thái "không rõ" không bao giờ kích hoạt hành động phá huỷ.
- **Quy tắc:** Ước tính lời gọi API/phút trước khi chạy bộ điều phối.
- Xem thêm: QL-B10

### QL-CHK-12 — GPU tầng cao: metadata đúng tầng và xác nhận tên GPU thật
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 12
- **Cách làm:** Metadata có `machine_shape` + `competition_sources` đúng tầng (A18); xác nhận tên GPU thật trong log (`nvidia-smi`).
- **Quy tắc:** Mọi job RTX/L4 phải qua cả hai kiểm này.
- Xem thêm: QL-A18

### VQ-12 — Output kernel vẫn nằm trên Kaggle sau khi xong; khung chat mới tự tải lại
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3 · 10/12/2026
- **Cách làm:** Output kernel vẫn nằm trên Kaggle sau khi kernel xong, nên chat mới tải lại được nếu có token của tài khoản sở hữu: `pip install -q "kaggle>=1.7"`; `KAGGLE_API_TOKEN=<token> kaggle kernels status <owner>/<slug>`; `KAGGLE_API_TOKEN=<token> kaggle kernels output <owner>/<slug> -p <thư mục>`. Handoff ghi bảng kernel id → file output → bước xử lý sau khi tải (`MANIFEST.md`, `run.py` + `kernel-metadata.json` nguyên bản ở `experiments/vector_search/kaggle/pushed/`).
- **Quy tắc:** Lưu bản sao script + metadata đã đẩy và bảng kernel id → output để mọi phiên sau tái thu kết quả được.

## Kế thừa từ HMM-Develop — vận hành (8 mục)

### HMM-CORE-6 — (HMM) Giới hạn phiên 12 h: ngân sách thời gian trong job, ghi theo biến thể, resume
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 6
- **Cách làm:** Job tự có ngân sách thời gian, ghi kết quả theo từng biến thể và resume khi đẩy lại.
- **Quy tắc:** Không để job chạm mốc 12 h; mỗi biến thể xong là ghi ngay.
- Xem thêm: HMM-OPS-10, HMM-GAP-2

### HMM-CORE-7 — (HMM) API Kaggle có ngân sách
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 7
- **Cách làm:** Gate gọi API giữa các tiến trình, poll thích ứng, suy hoàn tất từ log, gọi status thưa.
- **Quy tắc:** Mọi lời gọi Kaggle đi qua một cổng chung có giãn cách và backoff.
- Xem thêm: HMM-OPS-32, HMM-OPS-33

### HMM-GAP-8 — (HMM→qlab) Huỷ phiên bằng SDK và đọc log trực tiếp
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 8 (L21, L22)
- **Cách làm:** Huỷ qua SDK thì không mất log/output khi bỏ một lần thử; log trực tiếp cho thấy NO_GPU / GPU_OK trong vài giây thay vì chờ kết thúc.
- **Quy tắc:** Thay `kernels delete` bằng `cancel()` SDK, thêm `live_log()`. Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu trạng thái mới.

### HMM-OPS-19 — (HMM) Slug: `_` bị đổi thành `-`; tên phải ổn định để resume
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L19; PDF2 §2; `gpu_dispatch.make_slug`
- **Cách làm:** Sinh slug bằng một hàm duy nhất, dùng `-`.
- **Quy tắc:** qlab: ĐÃ CÓ (slug sinh trong orchestrator); nên có test `make_slug(x) == make_slug(make_slug(x))`.

### HMM-OPS-20 — (HMM) Mỗi dataset lớn gắn vào làm khởi động lâu thêm ~17 phút
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L20; PDF2 §2; `kaggle/cpu/build_cpu.py` (`mount_s`)
- **Cách làm:** Chỉ gắn dataset cần; đo `mount_s` trong manifest.
- **Quy tắc:** qlab: MỘT PHẦN (một dataset assets duy nhất); thêm `mount_s` (lúc script bắt đầu trừ `pushed_at`) vào ledger.

### HMM-OPS-21 — (HMM) Huỷ phiên: CLI không huỷ được, SDK có `cancel_kernel_session`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L21; `research/sched/gpu_dispatch.py` (`KaggleGPU.cancel`, `session_id`); HANDOFF_V9 §0.3.9
- **Cách làm:** Lấy session id từ redirect của `DownloadKernelOutput` (`download_zip/<id>`), chạy được cả khi QUEUED. Bộ kiểm an toàn của Claude Code có thể chặn lệnh huỷ, cần người dùng cho phép.
- **Quy tắc:** qlab: GAP (đang `kernels delete -y`, mất log/output) — dùng `cancel()` qua `kagglesdk` theo `hmm_ref/sched/gpu_dispatch.py` (token trong tiến trình, không in), giữ `delete` dự phòng, xin phép một lần trong chat.

### HMM-OPS-22 — (HMM) Đọc được log khi kernel ĐANG chạy
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L22; `gpu_dispatch.KaggleGPU.log(live=True)`; `automation/gpu_watch.py`
- **Cách làm:** SDK `GetKernelSessionLogsStream` (SSE) cho log trực tiếp; `kernels output` của kernel đang chạy trả log một phần; thấy `GPU_OK`/`NO_GPU` trong vài giây.
- **Quy tắc:** qlab: GAP — `live_log()` ≤ 1 lần/job trong 3 phút đầu; `GPU_OK` → `seen_output=True`, `t_gpu_ok`; `QLAB_NO_GPU` → requeue ngay.

### HMM-OPS-33 — (HMM) Poll thích ứng có ngân sách
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L33; `gpu_dispatch._poll` (`min(600, 0.25*rem)`)
- **Cách làm:** `next_poll = max(60, min(600, 0.25 × thời gian còn lại ước tính))`; toàn cục 20–30 poll/phút; job dài poll thưa.
- **Quy tắc:** qlab: GAP (`LOG_EVERY=180` cố định) — `j["next_check"] = now + max(180, min(1800, 0.25*(est_h*3600 - elapsed)))`, quá `est_h` thì về 180 s.
