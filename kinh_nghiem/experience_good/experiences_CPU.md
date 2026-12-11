# Cách làm hay — CPU: phiên Kaggle CPU, song song, RAM, CPU của Claude

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 9 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (4 mục)

### HMMREF-L2 — Chỉ dùng GPU cho descriptor, HMM chạy CPU
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 2 · 27/11/2026
- **Cách làm:** GPU chỉ trích xuất descriptor (~2.3 T4-giờ cho k01–k04); toàn bộ HMM/thống kê chạy CPU (4 vCPU) từ feature bank đã cache (~4 GB), 121 lần chạy ghi registry. Mọi thí nghiệm sau đó lặp nhanh (2–10 phút/cấu hình đầy đủ).
- **Quy tắc:** Tách phần cần GPU thành bước trích xuất một lần, cache lại, rồi lặp thí nghiệm trên CPU.

### HMMREF-Q5 — Job trên 10 phút không chạy cục bộ
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 5
- **Cách làm:** Job > 10 phút đẩy lên Kaggle CPU vì container có thể khởi động lại.
- **Quy tắc:** Không chạy job dài trong container Claude; nếu buộc phải chạy thì phải resumable.
- Xem thêm: HMMREF-R4

### HMMREF-Q6 — Job bộ nhớ lớn chạy 1 job mỗi phiên CPU
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 6
- **Cách làm:** Job bộ nhớ lớn (Boreas, MSLS-SeqVLAD): 1 job mỗi phiên CPU.
- **Quy tắc:** Ước lượng RAM đỉnh trước khi ghép job vào cùng phiên.
- Xem thêm: HMMREF-R15

### HMMREF-Q13 — Runner CPU Kaggle: làn × ipar = 4 vCPU, job dài chạy trước, manifest đầy đủ
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §3 "Runner CPU"
- **Cách làm:** `kaggle/cpu/build_cpu.py <out> <acc/slug> <lanes> <sources> --jobs-json <file>`. Nguồn dạng `ds:owner/slug=fbname1+fbname2` hoặc `owner/kernel` (public); runner hợp nhất mọi nguồn theo từng file vào `fb/<tên>/dump/`. Mỗi job dùng `ipar` tiến trình (`HMMLOC_PAR`); làn × ipar = 4 vCPU; job dài chạy trước; manifest ghi wall, RAM đỉnh, commit lúc build, mã băm code. Thu về bằng `tools/collect.sh <acc> <slug>` gọi `research/merge_remote_runs.py` (idempotent).
- **Quy tắc:** Lấp đủ 4 vCPU bằng tiến trình, sắp job dài trước, ghi tài nguyên và phiên bản code vào manifest mỗi job.
- Xem thêm: HMMREF-R20

## Kế thừa từ HMM-Develop — vận hành (5 mục)

### HMM-OPS-60 — (HMM) RAM host: đo peak RSS từng job; hai job nặng một phiên dễ OOM-kill
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L60; `kaggle/cpu/build_cpu.py`; `research/sched/costs.py:38` (R15)
- **Cách làm:** Đo peak RSS cây tiến trình, đặt `oom_suspect` khi rc −9/137.
- **Quy tắc:** qlab: GAP (A20 hai worker SIGKILL, "chưa có số đo") — theo dõi `VmHWM` từng worker (`/proc/<pid>/status`) mỗi 30 s, ghi `summary.json` `worker_peak_rss_gb`; trước spawn đảm bảo `nw × ước_tính_RAM_worker ≤ 0.8 × MemTotal`, không thì giảm `nw`.

### HMM-OPS-61 — (HMM) Song song bằng tiến trình, không bằng luồng BLAS
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L61; `kaggle/cpu/build_cpu.py`; ISSUES A92
- **Cách làm:** `OMP_NUM_THREADS = vCPU // (lanes × ipar)`; ipar giới hạn ở vCPU.
- **Quy tắc:** qlab: GAP — CNRG đổi `torch.set_num_threads(os.cpu_count())` thành `max(1, os.cpu_count() // int(os.environ.get("QLAB_NWORKERS", "1")))`; đặt `OMP_NUM_THREADS`, `MKL_NUM_THREADS` trong `env` khi `Popen`.

### HMM-OPS-64 — (HMM) Song song trong job phải cho kết quả giống hệt từng bit
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L64; `hmmloc/exp/par.py` (`pmap`, `argmin_first`); `tests/test_par.py`
- **Cách làm:** Giữ thứ tự, chọn phần tử nhỏ nhất đầu tiên theo thứ tự lưới; có test.
- **Quy tắc:** qlab: N/A hiện tại; áp dụng ngay nếu song song hoá grid κ hoặc allocator.

### HMM-OPS-65 — (HMM) Mô hình chi phí của song song CPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L65; `research/sched/costs.py`, `plan.py`; ISSUES A57
- **Cách làm:** `t(ipar) = t1 · ((1−f) + f/ipar)`; bộ nhớ `m1 · (1 + 0.5(ipar−1))`; job ≥ 20 phút chạy một mình; lanes × ipar = 4 vCPU; RAM ≤ 26 GB; phiên ≤ 11 h.
- **Quy tắc:** qlab: N/A trực tiếp; dùng khi đưa pha CPU (phân tích, κ trên CPU) lên kernel CPU.

### HMM-OPS-66 — (HMM) VM L4×4 (48 vCPU, 189 GB RAM) dùng cho việc CPU nặng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L66; D38a; `plan.py` (`plan_mixed`); `kaggle/cpu/build_cpu.py --l4`
- **Cách làm:** Việc CPU nặng chạy trên VM L4×4; phiên CPU 4 vCPU cho việc nhẹ.
- **Quy tắc:** qlab: tuỳ chọn — pha CPU-bound lớn (vd phân tích trace) chạy trên VM L4 thay vì máy cục bộ.
