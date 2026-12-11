# Cách làm hay — GPU: tầng RTX/L4/T4, VRAM, dtype, kernel

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 16 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (6 mục)

### HMMREF-Q7 — GPU chỉ cho trích xuất/hình học; smoke trên phần cứng đích; batch tỉ lệ nghịch số pixel
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 7
- **Cách làm:** GPU chỉ dùng cho trích xuất descriptor / hình học, phần còn lại chạy CPU. Smoke test trên phần cứng đích trước khi chạy dài. Khi đổi kích thước ảnh, batch tỉ lệ nghịch với số pixel.
- **Quy tắc:** Dành GPU cho phần thật sự cần GPU; smoke trên đúng loại GPU sẽ chạy thật.
- Xem thêm: HMMREF-R16, HMMREF-L2

### QL-A39 — Chỉ cache những gì vừa: ứng viên KL-search của SliM
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A39 · 09/12/2026 (code V13)
- **Cách làm:** Cache mọi ma trận ứng viên của tìm nhóm SliM tốn (n_groups/2) × |W| × 4 B — khoảng 30 GB cho Llama-2-13B down_proj ở g64. Ứng viên được xử lý theo chunk ≤ 4 GB (số liệu giống hệt; kiểm với tham chiếu bằng chunk 3 ứng viên ép buộc).
- **Quy tắc:** Ước lượng đỉnh bộ nhớ cho mỗi phương pháp mới ở model/ô lớn nhất đã khoá trước khi release.

### QL-CHK-4 — Ước tính bộ nhớ cho T4 16 GB fp16
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 4
- **Cách làm:** Ước tính trọng số + cache kích hoạt + tạm GPTQ + logits theo đoạn cho T4 16 GB fp16 trước khi đẩy job.
- **Quy tắc:** Không đẩy job chưa có ước tính bộ nhớ cho GPU nhỏ nhất có thể nhận.
- Xem thêm: QL-A2, QL-A10, QL-A11

### QL-NUM-3 — Batch sinh văn bản tính theo bộ nhớ
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §"Rủi ro số học đã phòng trước" mục 3 · 07/12/2026
- **Cách làm:** Batch tính từ dung lượng KV-cache mỗi chuỗi so với VRAM còn trống, thay vì cố định 32 (cố định thì model 4B trên T4 có nguy cơ OOM).
- **Quy tắc:** Batch sinh văn bản phải suy ra từ VRAM còn trống, không hằng số.

### QL-NUM-4 — Fisher cho model > 2.5B trên GPU < 40 GB dùng ctx 512
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §"Rủi ro số học đã phòng trước" mục 4 · 07/12/2026
- **Cách làm:** Fisher cho model > 2.5B trên GPU < 40 GB dùng ngữ cảnh 512 token, ghi vào `PROV["fisher_ctx"]`.
- **Quy tắc:** Tham số chọn theo phần cứng phải ghi vào provenance.
- Xem thêm: QL-A22

### QL-NUM-5 — Giải phóng cache kích hoạt cũ trước GPTQ theo nhóm
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §"Rủi ro số học đã phòng trước" mục 5 · 07/12/2026
- **Cách làm:** `collect_fp_layer_stats` giải phóng cache kích hoạt cũ trước bước GPTQ theo nhóm (đỡ ~1.3 GB với model 4B).
- **Quy tắc:** Giải phóng tensor lớn không còn dùng trước stage tốn bộ nhớ kế tiếp.

## Kế thừa từ HMM-Develop — vận hành (10 mục)

### HMM-CORE-1 — (HMM) Khai báo đúng một `machine_shape` + grant cho mỗi kernel
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 1
- **Cách làm:** RTX PRO 6000 = `NvidiaRtxPro6000` + `competition_sources: ["generalist-gaming-agent"]`; L4×4 = `NvidiaL4` + `["gemma-4-developer-agent"]`; T4 = `NvidiaTeslaT4`. Grant competition bắt buộc `enable_internet: false`, nên model/dữ liệu/wheel nằm trong một dataset dùng chung.
- **Quy tắc:** Giá trị sai bị server âm thầm thay bằng tầng khác: luôn kiểm bằng `kernels pull -m` và `nvidia-smi` trong log.
- Xem thêm: HMM-OPS-01, HMM-OPS-02

### HMM-CORE-2 — (HMM) Guard GPU trong kernel: không có GPU thì thoát ngay
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 2
- **Cách làm:** Khoảng 10% phiên "GPU" lên máy chỉ có CPU; kernel thoát với mã riêng thay vì chạy chậm trên CPU.
- **Quy tắc:** Lệnh đầu tiên của kernel là guard GPU, thoát mã riêng khi không có GPU.
- Xem thêm: HMM-OPS-06

### HMM-CORE-5 — (HMM) Phần chung chạy một lần, chia việc bằng hàng đợi động
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 5
- **Cách làm:** Chia việc giữa các GPU/worker bằng hàng đợi động (`os.rename`), không chia tĩnh; worker chết thì respawn ≤ 2 lần.
- **Quy tắc:** Phần chung làm một lần ở tiến trình cha; worker nhận việc qua hàng đợi file nguyên tử.
- Xem thêm: HMM-OPS-49, HMM-OPS-50, HMM-GAP-3

### HMM-OPS-01 — (HMM) Tầng GPU do cặp `machine_shape` + `competition_sources` quyết định
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L01; `research/sched/gpu_dispatch.py` (`TIERS`)
- **Cách làm:** RTX PRO 6000 = `NvidiaRtxPro6000` + `["generalist-gaming-agent"]`; L4×4 = `NvidiaL4` + `["gemma-4-developer-agent"]` (tên `NvidiaL4X4` không tồn tại); T4×2 = `NvidiaTeslaT4` không kèm competition. Thiếu grant thì Kaggle âm thầm cấp T4 (hoặc CPU).
- **Quy tắc:** Khai cặp tầng/grant từ một bảng `TIERS` duy nhất. qlab: ĐÃ CÓ (`qlab/orchestrate.py` `STAGES`, LESSONS A18).

### HMM-OPS-48 — (HMM) Mỗi GPU một tiến trình độc lập, không dùng DDP
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L48; `kaggle/l4x4/launcher.py`
- **Cách làm:** `subprocess.Popen` với `CUDA_VISIBLE_DEVICES`; không dùng `multiprocessing` fork trong notebook.
- **Quy tắc:** Multi-GPU = nhiều tiến trình độc lập. qlab: ĐÃ CÓ (`jobs.main()` gọi `Popen` với `CUDA_VISIBLE_DEVICES=i%ngpu`).

### HMM-OPS-49 — (HMM) Hàng đợi động bằng thư mục file thay cho chia tĩnh
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L49; `kaggle/l4x4/launcher.py`, `worker.py`, `common.py`
- **Cách làm:** Worker nhận việc bằng `os.rename` nguyên tử (`todo/` → `claimed/<w>/`); việc xếp theo LPT; worker ưu tiên việc dùng model đã nạp (`prefer`).
- **Quy tắc:** Không chia `CFG[key][i::nw]`. qlab: GAP (κ-cal 4.8 h vs RTN vài phút làm GPU chờ) — parent ghi `OUT/queue/todo/<rank>_<name>.json` theo `est_s` giảm dần, worker `os.rename` sang `claimed/w{i}/`, `FileNotFoundError` thì lấy file kế.

### HMM-OPS-50 — (HMM) Phần chung làm MỘT lần ở tiến trình cha
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L50; `kaggle/l4x4/launcher.py` (S1 pre-read); HUONG_DAN_L4x4
- **Cách làm:** Stage S0–S6: probe, pre-read trọng số (16 luồng), copy hub cache một lần, rồi spawn worker.
- **Quy tắc:** qlab: GAP ưu tiên cao (B7 phí 20–40% GPU-giờ) — `phase_shared(CFG)` ở worker 0 ghi `OUT/shared/*.pt` + `sha256` + `READY`; worker khác poll `READY`. Hoặc tách phase chung thành job riêng, job biến thể khai `after` + `kernel_sources`.

### HMM-OPS-53 — (HMM) Dò batch 97% throughput và xử lý OOM khi chạy
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L53; `kaggle/l4x4/task_extract.py` dòng 249–395
- **Cách làm:** Chọn batch nhỏ nhất đạt 97% throughput đỉnh trong giới hạn `0.9 · VRAM / WPG`; gặp OOM thì chia đôi batch chạy lại và giảm batch cho các unit sau.
- **Quy tắc:** qlab: MỘT PHẦN — bọc forward eval PPL/Fisher bằng `try/except torch.cuda.OutOfMemoryError`, chia đôi rồi `torch.cuda.empty_cache()`, ghi `oom_splits` vào `PROV`.

### HMM-OPS-57 — (HMM) Đo hiệu suất GPU ngay trong kernel
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L57; `kaggle/l4x4/launcher.py`, `monitor.py`
- **Cách làm:** `nvidia-smi` lấy mẫu mỗi 30 s ghi `gpu_util.csv`; ghi `unit_walls.csv`; manifest có sha256.
- **Quy tắc:** qlab: GAP (A12 nghẽn khởi chạy kernel chỉ thấy qua thời gian chạy) — thread trong `jobs.main()` chạy `nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader` mỗi 30 s vào `OUT/gpu_util.csv`, kèm `MemAvailable` từ `/proc/meminfo`.

### HMM-OPS-59 — (HMM) GPU thường không nằm trên đường găng; gom việc nhỏ vào một phiên
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L59; PDF2 §3.5
- **Cách làm:** Một phiên L4×4 đủ cho 426 nghìn cặp trong 55 phút; không cần dàn GPU ra nhiều phiên.
- **Quy tắc:** Với qlab phần lớn N/A (đường găng là GPU); giữ ý: gom việc nhỏ vào một phiên thay vì nhiều phiên lẻ (mỗi phiên tốn chờ hàng đợi và mount).
