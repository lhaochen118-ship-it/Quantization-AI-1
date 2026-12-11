# Lỗi đã mắc — CPU: phiên Kaggle CPU, song song, RAM, CPU của Claude

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 14 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (8 mục)

### HMMREF-R4 — Container khởi động lại giết job CPU cục bộ (A30 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R4 · 28/11/2026
- **Chuyện gì xảy ra:** Container của phiên Claude khởi động lại, giết job CPU đang chạy cục bộ.
- **Quy tắc:** Job > 10 phút KHÔNG chạy cục bộ: đẩy lên phiên CPU Kaggle (`kaggle/cpu/build_cpu.py`); job cục bộ phải resumable.
- Xem thêm: QL-B13, HMMREF-Q5

### HMMREF-R15 — Hai job Boreas song song trong một phiên CPU 30 GB → OOM kill
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R15 · 28/11/2026
- **Chuyện gì xảy ra:** Hai job Boreas (48k query × 6.5k node) chạy song song trong một phiên CPU 30 GB bị OOM kill (rc −9).
- **Quy tắc:** Job bộ nhớ lớn (Boreas, MSLS-SeqVLAD) chạy 1 job/phiên; runner ghi rc −9 thành lỗi rõ ràng.

### HMMREF-R20 — Phiên CPU chỉ chạy 2 job trên 4 vCPU; tăng luồng BLAS không giúp
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R20 · 29/11/2026
- **Chuyện gì xảy ra:** Phiên CPU chỉ chạy 2 job trên 4 vCPU; job dài chạy một tiến trình; tăng luồng BLAS không nhanh hơn (đo: 203 s → 199.5 s).
- **Quy tắc:** Song song bằng TIẾN TRÌNH trong job (`hmmloc/exp/par.py`, chính xác từng bit, 203 s → 64.7 s); làn × ipar = 4; lập lịch bằng `research/sched/plan.py`.

### QL-A45 — Cả bốn job 70B chết im lặng ngay sau nạp dữ liệu (snapshot toàn model ra đĩa)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A45 · 09/12/2026 (V14 70B jobs v1)
- **Chuyện gì xảy ra:** Dry run chỉ snapshot 2 layer; job thật snapshot cả 80 layer (141 GB) ra đĩa local. Mỗi job chết vài giây sau `model=...` không traceback (dấu hiệu host OOM kill). Tốn ~4×5 phút RTX.
- **Nguyên nhân:** Khả năng cao 141 GB page cache bẩn bị tính vào cgroup container, cộng ~110 GB trọng số pinned không thu hồi được (giới hạn cgroup 188 GB). Sửa: fsync mỗi file layer và `posix_fadvise(DONTNEED)` sau ghi và sau đọc; kiểm root snapshot là đĩa thật (không tmpfs) đủ chỗ; log bộ nhớ host (max RSS và cgroup `memory.current`) mỗi 20 layer.
- **Quy tắc:** Dry run phải chạy mỗi stage ở kích thước đầy đủ ít nhất một lần khi bộ nhớ hoặc IO tăng theo cỡ model (snapshot, restore); 2 layer là không đủ. Log bộ nhớ host ở mọi ranh giới stage để định vị được kill im lặng.

### QL-A46 — Snapshot ra đĩa vẫn bị tính là bộ nhớ container; thay bằng đọc lại file nguồn + replay AWQ
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A46 · 09/12/2026 (V14 70B jobs v2/v3)
- **Chuyện gì xảy ra:** Log mới (A45) cho thấy: trọng số host pinned hiện là `shmem` 105 GB; mỗi file snapshot ghi vào `/tmp` (overlay) vẫn bị tính là `file` memory ~1.7 GB/layer, `fsync` + `fadvise(DONTNEED)` không nhả; container chạm giới hạn ở snapshot layer 60–80 và bị kill không traceback. Tốn 2 × 4 lần thử RTX ngắn.
- **Nguyên nhân:** Ghi đĩa local trên overlay root của Kaggle bị tính vào bộ nhớ. Sửa: model offload không ghi snapshot; `snapshot_weights(model, from_source=True)` trỏ tới file input đã kiểm sha, `restore_weights` đọc lại (≈ 2 phút ở 1.1 GB/s); sau AWQ, `from_source="awq"` đọc lại file và replay các chỉnh sửa AWQ đã ghi (scale + clip, ≈ 2 GB host) bằng cùng `_awq_apply` trên cùng thiết bị. Test: restore từ nguồn bit-exact, replay AWQ bit-exact, AWQ offload = AWQ thường trú.
- **Quy tắc:** Trên Kaggle, coi mọi file tạm lớn ghi vào overlay root là RAM trừ khi đo được điều ngược lại. Khi debug kill im lặng, log `memory.stat` (anon / file / shmem), không chỉ RSS.

### QL-A48 — Job AWQ 70B bị host OOM killer giết sau 3/4 biến thể (bộ nhớ pinned không trả lại)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A48 · 10/12/2026 (V14 L70-A)
- **Chuyện gì xảy ra:** `shmem` giữ 135 GB sau AWQ: 105 GB trọng số offload + ~30 GB bộ đệm feature AWQ. Max RSS 180/188 GB, process bị kill trong biến thể thứ 4 (`tier_row_fisher_234_rtnq`); giữ được kết quả 3 biến thể đầu.
- **Nguyên nhân:** Bộ đệm feature đã giải phóng sau transform nhưng là pinned, nên CUDA host caching allocator giữ các block. Sửa: bộ đệm feature AWQ không pin nữa (giá trị không đổi); chạy `gc.collect()` + `torch._C._host_emptyCache()` sau AWQ; biến thể thiếu chạy lại riêng là `v14-l70-a2`.
- **Quy tắc:** Bộ nhớ host pinned không bao giờ trả lại OS khi process còn sống. Chỉ pin bộ đệm sống suốt job.

### QL-B5 — Chạy 2 smoke song song trên 4 CPU
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B5 · 07/12/2026
- **Chuyện gì xảy ra:** Mỗi smoke chậm 2–3 lần; smoke calib bị kill do hết giờ.
- **Quy tắc:** Smoke chạy một cái một lần, model nhỏ, cấu hình tối thiểu.

### VQ-5 — Push bị từ chối vì vượt 5 phiên CPU batch đồng thời mỗi tài khoản
- **Nguồn:** `handoff/HANDOFF_WORK.md` §3; `handoff/HANDOFF_RESEARCH.md` §1 · 10/12/2026
- **Chuyện gì xảy ra:** Push lỗi "Maximum batch CPU session count of 5". Kaggle CPU: 4 vCPU (2 core + HT), 32 GB RAM, ~140 GFLOPS fp32 với 2 thread, chậm hơn cloud container ~3 lần; torch 2.11, transformers 5.20, internet bật.
- **Quy tắc:** Lập lịch tối đa 5 phiên CPU đồng thời/tài khoản; job vượt quá để trong hàng đợi (`account: null`) và đẩy khi có phiên trống.
- Xem thêm: CQ-4

## Kế thừa từ HMM-Develop — vận hành (5 mục)

### HMM-GAP-12 — (HMM→qlab) Chẩn đoán SIGKILL/nghẽn bằng đoán vì thiếu heartbeat, peak RSS, `gpu_util.csv`, `oom_score_adj`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 12 (L63, L60, L57, L62)
- **Chuyện gì xảy ra:** qlab A20 (worker SIGKILL) và A12 (nghẽn khởi chạy kernel) phải chẩn đoán bằng đoán thay vì số đo.
- **Quy tắc:** Thêm heartbeat, peak RSS, `gpu_util.csv`, `oom_score_adj` cho worker. Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu.

### HMM-GAP-13 — (HMM→qlab) Oversubscription luồng CPU trong CNRG
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 13 (L61)
- **Chuyện gì xảy ra:** CNRG gọi `torch.set_num_threads(os.cpu_count())` trong mỗi worker (2 worker / 4 vCPU).
- **Quy tắc:** Chia luồng theo số worker (xem HMM-OPS-61). Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu.

### HMM-OPS-62 — (HMM) Worker fork bị OOM-kill làm `multiprocessing.Pool` treo > 9 h
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L62; ISSUES A92; `hmmloc/exp/par.py`, `tests/test_par.py`; HANDOFF_V9 §0.3.1
- **Chuyện gì xảy ra:** 13 phiên treo > 9 h vì worker fork bị OOM-kill.
- **Quy tắc:** Dùng `ProcessPoolExecutor`, bắt `BrokenProcessPool`; `oom_score_adj=1000` cho worker; chạy lại phần còn lại với nửa số worker, cuối cùng tuần tự; kết quả giống hệt từng bit. qlab: MỘT PHẦN (`Popen` + `p.wait()` không treo) — ghi `1000` vào `/proc/self/oom_score_adj` đầu `main()` khi `QLAB_WORKER` đặt; dùng `par.py` nếu song song hoá grid.

### HMM-OPS-63 — (HMM) Job dài không có output tới khi kết thúc nên không thấy treo
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L63; ISSUES A92; `kaggle/cpu/build_cpu.py` (heartbeat 600 s)
- **Chuyện gì xảy ra:** Không có output cho tới khi job kết thúc (A92), job treo không phát hiện được.
- **Quy tắc:** Heartbeat 10 phút. qlab: GAP — thread trong `qlab.py` in `[hb] <utc> stage=<PROV['stage']> elapsed=<s> rss=<GB>` mỗi 600 s; orchestrator: RUNNING > 2× `est_h` và 30 phút không heartbeat mới → `ev("HANG_SUSPECT")`.

### HMM-OPS-67 — (HMM) Dùng container cục bộ để tính nặng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L67; ISSUES A73; D36; `AGENTS.md` §4
- **Chuyện gì xảy ra:** Tính nặng trên container cục bộ (A73).
- **Quy tắc:** Dispatch lên Kaggle; cục bộ chỉ kiểm ≤ 2 ô, mỗi lần một smoke. qlab: ĐÃ CÓ (B5).

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (1 mục)

### QL-A65 — E06 (job CPU) cache sai số RTN của mọi tier ở fp32 → OOM trên CPU Kaggle với Qwen3-1.7B
- **Nguồn:** V17, 11/12/2026 09:24 UTC. `v17-e06-q17b-s0`: `Killed` sau 156 s, ERROR_CLASS `OOM_SUSPECT`. `job_estsem` giữ model fp32 (6,8 GB), bản sao `W0` (6,8 GB) và `DEL` cho 3 tier (3 × 6,8 GB) ≈ 34 GB, vượt RAM 30 GB của CPU Kaggle. Bản 0.6B (≈ 12 GB) và chạy thử cục bộ không lộ lỗi.
- **Quy tắc:** trước khi đẩy job CPU, ước tính RAM đỉnh = Σ các bản sao toàn model (model + clone + cache theo tier) cho model **lớn nhất** trong plan, không chỉ model dùng để thử. Cache theo tier chỉ bật khi tổng < ~20 GB; không thì tính lại theo module (`cache_del`, mặc định bật khi < 0,8B tham số linear). `test_v17.estsem` kiểm tra hai đường cho kết quả trùng khớp.
- _Có ở nhánh: 17._
