# Lỗi đã mắc — Cơ chế nền tảng Kaggle: metadata, API, rate limit, logs, dataset, offline

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 62 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (18 mục)

### HMMREF-L6 — Kernel Kaggle lỗi ở dòng cuối script sau khi đã chạy xong phần chính
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 6 · 27/11/2026
- **Chuyện gì xảy ra:** k02 lỗi ở dòng ghi report sau khi trích xuất xong (dữ liệu vẫn dùng được).
- **Quy tắc:** Kiểm tra mọi biến dùng ở cuối script trước khi đẩy kernel; khi khảo sát dùng `--file-pattern` để chỉ tải log/meta.

### HMMREF-R5 — Script Kaggle > ~1 MB bị từ chối (A31 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R5 · 28/11/2026
- **Chuyện gì xảy ra:** Push script kernel lớn hơn ~1 MB bị Kaggle từ chối.
- **Quy tắc:** Payload lớn đưa vào dataset (`build.py --payload-dataset`).

### HMMREF-R6 — Upload dataset bằng symlink ra zip rỗng (22 B)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R6 · 28/11/2026
- **Chuyện gì xảy ra:** Thư mục upload chứa symlink nên dataset là zip rỗng 22 B.
- **Quy tắc:** Không dùng symlink khi upload (dùng hardlink `cp -al`); sau upload kiểm size > 0 bằng `datasets list`.

### HMMREF-R7 — `kag.sh` timeout 120 s cắt upload/tải lớn
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R7 · 28/11/2026
- **Chuyện gì xảy ra:** Wrapper `kag.sh` mặc định timeout 120 s làm đứt upload/tải lớn.
- **Quy tắc:** Lệnh dài đặt `KAG_TIMEOUT` (upload/tải ≥ 1800 s).

### HMMREF-R8 — Kernel nguồn ở trạng thái ERROR không mount được (k02)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R8 · 28/11/2026
- **Chuyện gì xảy ra:** Output của kernel k02 (ERROR) không gắn được làm nguồn cho kernel khác.
- **Quy tắc:** Chỉ dùng output kernel COMPLETE làm nguồn; dữ liệu quan trọng đưa vào dataset.

### HMMREF-R9 — Smoke test trên T4 kẹt hàng đợi > 25 phút
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R9 · 28/11/2026
- **Chuyện gì xảy ra:** Smoke chạy riêng trên T4 kẹt hàng đợi hơn 25 phút.
- **Quy tắc:** Smoke chạy thẳng trên phần cứng đích, tập con nhỏ (`--smoke`).

### HMMREF-R10 — Gắn dataset ảnh khổng lồ làm phiên chậm 17 phút
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R10 · 28/11/2026
- **Chuyện gì xảy ra:** Gắn dataset ảnh rất lớn khiến phiên khởi động chậm 17 phút.
- **Quy tắc:** Chỉ gắn dataset phiên thật sự cần.

### QL-A14 — Kaggle âm thầm chạy kernel "GPU" trên CPU với tài khoản không được cấp GPU
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A14
- **Chuyện gì xảy ra:** acc29, acc16: quota hiện 30 h nhưng `used` mãi 0.00 h; kernel vẫn báo RUNNING, không lỗi. 4 job (`forq-q17-w3/w4`, `wq-smol17-w2g128/w2g64`) bò trên CPU 7.5 giờ (bình thường ~1.8 h trên T4), phải xoá và đẩy lại lúc 00:43.
- **Nguyên nhân:** Kernel không tự kiểm có GPU. Bộ điều phối ưu tiên tài khoản nhiều quota nhất nên đúng 2 tài khoản này nhận job GPU. Dấu hiệu `QUOTA … acc29=30.0 acc16=30.0` không đổi suốt 8 giờ đã nằm trong `events.log` nhưng watcher không kiểm. Sửa: (1) header kernel GPU: không có `nvidia-smi` hợp lệ thì in `QLAB_NO_GPU` và `exit 3` trong vài giây; `release.py` kiểm guard có trong mọi script build và chạy thử guard. (2) Bộ điều phối thấy `QLAB_NO_GPU` thì cấm tài khoản cho GPU (`work/nogpu.json`) và đẩy lại, không tính vào retry/stage. (3) Dự phòng: job GPU RUNNING > 1 h mà quota tài khoản (lần đọc mới) không giảm thì xoá, cấm, đẩy lại.
- **Quy tắc:** Mỗi tài nguyên trả phí/khan hiếm phải được xác nhận đang được dùng thật (quota giảm, `nvidia-smi` trong log), không tin trạng thái RUNNING. Watcher kiểm cả quota tài khoản đang chạy job GPU.
- Xem thêm: QL-A18

### QL-A16 — Chẩn đoán (sai) gốc A14/B2: tưởng nền tảng chỉ hỗ trợ T4
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A16 · 08/12/2026 02:14 UTC
- **Chuyện gì xảy ra:** `--accelerator` được gửi nguyên chuỗi làm `machine_shape`; tài liệu SDK chỉ ghi `NvidiaTeslaT4` (và TPU). Probe trên `acc29`: yêu cầu `NvidiaTeslaT4` có Tesla T4 thật; yêu cầu `NvidiaRtxPro6000` thì server ghi nhận RTX nhưng cấp máy không GPU. Tài khoản khác: server ghi đè thành `NvidiaTeslaT4` (`kernels pull -m` cho kernel đẩy `NvidiaL4X4` ra `machine_shape: NvidiaTeslaT4`). 148 lần đẩy RTX và 72 lần L4: 0 lần có RTX/L4, 100% T4. Đã thêm bậc "chỉ T4" (`work/t4only.json`): kernel không GPU sau yêu cầu khác T4 thì tài khoản chỉ được đẩy T4; không GPU cả khi yêu cầu T4 mới cấm hẳn. Kiểm quota đứng yên chỉ so trong cùng chu kỳ (`refreshAt`) và so tuyệt đối để reset tuần (nạp lại 30 h) không làm xoá nhầm job.
- **Nguyên nhân:** Kết luận về nền tảng trước khi loại hết lỗi phía mình (xem A17, A18).
- **Quy tắc:** Sau khi đẩy, đọc `machine_shape` server ghi nhận (`kernels pull -m`) và `nvidia-smi` trong log. Không tin tham số mình gửi.
- Xem thêm: QL-A17, QL-A18

### QL-A17 — Sửa kết luận A16: lỗi nằm ở code của mình (tên accelerator sai, gửi đồng thời `enable_gpu`)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A17 · 08/12/2026
- **Chuyện gì xảy ra:** Chủ dự án phản biện đúng. (1) Tên `NvidiaL4X4` không tồn tại: server ghi `machine_shape: None`, và vì metadata có `enable_gpu: true` nên âm thầm cấp T4; 72 lần "L4" thực chất là T4. (2) Metadata gửi đồng thời `enable_gpu: true` (cờ cũ) và accelerator. Probe 02:20–02:30: `NvidiaL4` (enable_gpu false) ghi nhận L4 nhưng chạy T4; `NvidiaRtxPro6000` (enable_gpu false) QUEUED > 10 phút — có thể 98 lần STUCK trước đây là kernel đang xếp hàng RTX thật bị quy tắc 10 phút xoá.
- **Quy tắc:** Không kết luận "nền tảng không hỗ trợ" khi chưa loại hết lỗi phía mình. Mọi tên accelerator phải kiểm bằng `kernels pull -m` và `nvidia-smi`. Trước khi đổi chiến lược, xin cấu hình đã chạy được từ khung chat khác.

### QL-A18 — Nguyên nhân thật của "không bao giờ được RTX/L4": metadata thiếu `competition_sources`
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A18 · 08/12/2026
- **Chuyện gì xảy ra:** RTX PRO 6000 chỉ được cấp với `machine_shape: NvidiaRtxPro6000` + `competition_sources: ["generalist-gaming-agent"]`; L4×4 với `NvidiaL4` + `["gemma-4-developer-agent"]`. 148 lần đẩy RTX và 72 lần L4 đều thành T4 hoặc CPU; 4 job chạy CPU 7.5 giờ; toàn bộ thí nghiệm chạy trên T4 thay vì RTX 96 GB. Sửa: mỗi tầng ghi `machine_shape` + grant vào metadata, bỏ `--accelerator`; loại tĩnh `acc29`/`acc16` chỉ T4, `acc27` không L4; gặp "accept competition rules" thì loại cặp (tài khoản, tầng); NO_GPU trên RTX/L4 tính là 1 lần thử của tầng (~10% phiên ra CPU ngẫu nhiên), không cấm tài khoản; trên T4 thì 2 lần mới cấm; kiểm quota đứng yên chỉ cho T4. Xác minh đầu-cuối 02:36 UTC: probe nhận NVIDIA RTX PRO 6000 Blackwell. Bản sao kinh nghiệm HMM ở `experiments/hmm_ref/`.
- **Nguyên nhân:** Kinh nghiệm này đã có trong repo HMM-Develop (`research/sched/gpu_dispatch.py`, ledger 107 lần RTX thành công) nhưng không được đọc trước khi viết bộ điều phối.
- **Quy tắc:** Trước khi xây hạ tầng, đọc kinh nghiệm hạ tầng đã có trong các repo khác của chủ dự án. Khi chủ dự án nói "chỗ khác làm được", đi tìm cấu hình chạy được trước, không giả thuyết về nền tảng.
- Xem thêm: QL-CHK-12, HMMREF-Q12

### QL-A24 — Kaggle dataset tự giải nén `*.gz` → kernel offline không tìm thấy file
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A24
- **Chuyện gì xảy ra:** Dataset `qlab-assets` upload `c4-*.json.gz`; Kaggle lưu thành `c4-*.json`. Kernel offline đầu tiên chết ở bước tải C4 (~23 phút, sau khi load model). Sửa: `local_asset` nhận bản không đuôi .gz; `open_text` mở cả hai định dạng; kiểm sha256 NỘI DUNG giải nén (`GZ_CONTENT_SHA256`) vì sha trong manifest là của file .gz; test cả 2 bố cục + sha sai.
- **Quy tắc:** Sau khi tạo dataset, liệt kê `kaggle datasets files` và đối chiếu với manifest trước khi cho job dùng; tốt nhất chạy 1 kernel CPU "asset smoke" đọc mọi file bằng đúng loader trước khi đẩy job GPU. Tải dữ liệu chạy trước khi load model (fail fast).

### QL-A40 — Nạp model chiếm 38.5% GPU-giờ V13 (mmap lười trên `/kaggle/input` gcsfuse)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A40 (+ addendum ở A41) · 09/12/2026 (audit lập kế hoạch V14)
- **Chuyện gì xảy ra:** Audit 42 log kernel V13 (boot → dòng `model=` so với `DONE`): 8.9/23.2 GPU-h dùng để nạp trọng số khi GPU nhàn rỗi. Llama-2-13B (3 phần kernel gắn, symlink) 4 715 s = 62% thời gian job; Llama-3-8B 187 s = 12%; Qwen2.5-3B 100 s = 15%. Thanh tiến độ hiện 60 s cho tensor đầu tiên; với tốc độ đó trọng số 70B mất ~7 h mỗi job.
- **Nguyên nhân:** `from_pretrained` truy cập ngẫu nhiên lười (mmap) trên `/kaggle/input` là mount `fuse.gcsfuse`. Đọc tuần tự file 70B theo layer trên kernel CPU: 0.15 GB/s (1 luồng), 0.31 GB/s (8 luồng, kèm sha256).
- **Quy tắc:** Đọc shard tuần tự, khối lớn, nhiều luồng vào RAM hoặc đĩa local trước khi nạp. Với model stream, re-shard theo layer trên kernel CPU (miễn phí) và prefetch layer ℓ+1 trong lúc chạy layer ℓ. Mọi job log thời gian nạp riêng; job nào nạp > 10% thời gian chạy thì điều tra. Trước khi lập ngân sách GPU, audit GPU-giờ của đợt trước thực sự đi đâu.

### QL-B2 — Tin rằng `--accelerator NvidiaRtxPro6000` cho RTX PRO 6000
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B2 · 07/12/2026
- **Chuyện gì xảy ra:** Kaggle âm thầm cấp T4 x2 (xác minh bằng `nvidia-smi`). L4X4/L4/H100 xếp hàng > 15 phút. Chiến lược ước tính giờ dựa trên GPU lớn bị sai.
- **Quy tắc:** Trước khi chạy hàng loạt, probe 10 giây in `nvidia-smi -L` cho mọi accelerator. Job ghi `device_info` vào provenance. Ước tính thời gian theo T4.
- Xem thêm: QL-A18

### QL-B3 — Probe GPU để lại ở trạng thái QUEUED
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B3 · 07/12/2026
- **Chuyện gì xảy ra:** Probe chiếm slot, gây `Maximum batch GPU session count of 2 reached`.
- **Quy tắc:** Xoá probe ngay sau khi đọc kết quả.

### QL-B6 — Đẩy lại sau STUCK làm mất vị trí trong hàng đợi Kaggle
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B6 · 07/12/2026
- **Chuyện gì xảy ra:** Nhiều vòng chờ 10 phút do kernel bị xoá rồi đẩy lại xếp cuối hàng.
- **Quy tắc:** Quy tắc 10 phút × 3 là yêu cầu của chủ dự án nên giữ. Theo dõi tỉ lệ STUCK; nếu một accelerator luôn kẹt thì báo lại để cân nhắc.
- Xem thêm: QL-A17, QL-A30

### QL-B10 — Kaggle rate-limit endpoint `kernels status` theo IP; bộ điều phối xoá 288 kernel
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B10 · 07/12/2026
- **Chuyện gì xảy ra:** ~110 lời gọi/phút (status + logs cho ~55 job mỗi 60 s); từ ~17:16 mọi lời gọi status trả "rate limited". Bộ điều phối coi "không rõ" là "không có output" nên xoá 288 kernel T4 có thể đang chạy và đẩy lại liên tục. Mất ~2.7 giờ, không job GPU mới nào xong.
- **Nguyên nhân:** Gọi API quá dày; trạng thái không rõ bị xử lý như thất bại.
- **Quy tắc:** Hoàn tất đọc từ endpoint `logs` (không bị giới hạn; chỉ trả nội dung khi notebook đã kết thúc; `__results__.html` + `] DONE` và không có `worker failure`). Status gọi thưa (≤ 1 lần/10 phút/job, rải đều khi restart), gặp rate-limit thì dừng mọi lời gọi status 15 phút. Trạng thái không rõ không bao giờ dẫn tới xoá; chỉ xoá khi status xác nhận QUEUED ở chặng chưa cuối; T4 (chặng cuối) không xoá. Có test giả lập trong `otest`.

### VQ-1 — Kernel E2 DBpedia lỗi lần 1 vì thiếu faiss
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.1; `experiments/vector_search/kaggle/MANIFEST.md` · 10/12/2026
- **Chuyện gì xảy ra:** `qvs-e2-dbp-b*` v1 lỗi do image Kaggle CPU không có faiss; phải chạy tới version 3 (v2 lỗi đọc file > 2 GB, xem VQ-2). `runner_tail.py` giờ `import faiss`, nếu ImportError thì `pip install -q faiss-cpu` (kernel bật internet).
- **Nguyên nhân:** Không kiểm phụ thuộc có sẵn trên image Kaggle trước khi đẩy.
- **Quy tắc:** Kiểm mọi phụ thuộc ngoài torch/numpy trên image đích; script kernel tự cài (hoặc đóng gói wheel) phụ thuộc thiếu trước khi chạy phần chính.
- Xem thêm: VQ-2

## Kế thừa từ HMM-Develop — vận hành (16 mục)

### HMM-GAP-2 — (HMM→qlab) Job dài vượt giới hạn 12 h mất toàn bộ phần chưa ghi; đẩy lại làm từ đầu
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 2 (L10, L54, L52); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** Job bị cắt ở 12 h mất mọi phần chưa ghi (qlab A20: job 7 h SIGKILL; đẩy lại làm lại từ đầu).
- **Quy tắc:** `jobs.py` có ngân sách thời gian, không bắt đầu biến thể mới sau 11.3 h; orchestrator truyền `skip_done` khi đẩy lại. Trạng thái qlab (README 2026-12-08): **GAP**.

### HMM-GAP-5 — (HMM→qlab) Ngân sách API Kaggle: `ThreadPoolExecutor(12)` có thể nổ rate limit
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 5 (L32, L33, L103); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** qlab B10 từng mất 2.7 h vì rate limit.
- **Quy tắc:** Gate chéo tiến trình `_gate` 1.5 s / nghỉ 90 s khi bị giới hạn và `next_check` thích ứng. Trạng thái qlab (README 2026-12-08): **MỘT PHẦN**.

### HMM-OPS-02 — (HMM) Metadata mang hai grant → 29/29 kernel "RTX" chạy trên 2×T4
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L02; ISSUES A96
- **Chuyện gì xảy ra:** 29/29 kernel "RTX" chạy trên 2×T4.
- **Nguyên nhân:** `kaggle/l4x4/build.py` ghi sẵn grant L4, rồi `stage()` NỐI THÊM grant RTX thay vì thay thế; metadata hai grant → Kaggle cấp T4×2.
- **Quy tắc:** Khi đổi tầng xoá mọi grant khác rồi mới thêm grant mới. qlab: MỘT PHẦN (`build_jobs.write_kernel` dựng metadata mới); thêm test trong `test_qlab.py` (mỗi tầng `STAGES`: `competition_sources` == `[grant]` hoặc `[]`, `machine_shape` đúng) và assert trong `push()`.

### HMM-OPS-03 — (HMM) Sau push phải kiểm metadata trên server và GPU thật trong log
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L03; `AGENTS.md` §4 "Lesson A96"
- **Chuyện gì xảy ra:** A96 chỉ được phát hiện khi `kernels pull -m` cho thấy hai competition.
- **Quy tắc:** Với kernel đầu của mỗi builder mới/đợt GPU: `kernels pull -m`, so `machine_shape` + `competition_sources` và `gpu_names` thật; loại trừ lỗi code của mình trước khi đổ cho Kaggle. qlab: GAP — thêm `verify_pushed(job)` trong `qlab/orchestrate.py`, `ev("META_MISMATCH ...")` và dừng tầng nếu lệch; ghi `gpu_seen` vào ledger.

### HMM-OPS-04 — (HMM) Grant cuộc thi + `enable_internet: true` → `400 Bad Request` khi `SaveKernel`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L04; `research/data/G1_NEW_DATA.md` dòng 72–75
- **Chuyện gì xảy ra:** L4 + grant + internet bị từ chối, cùng kernel trên T4 thì được nhận; qlab gặp lại ở A20(3).
- **Quy tắc:** Kernel có grant phải offline, asset qua dataset. qlab: ĐÃ CÓ (A21 assets offline; `offline_ok()` → `ONLINE-ONLY` nhảy sang T4).

### HMM-OPS-09 — (HMM) Script kernel > ~1 MiB bị `400 Bad Request` ở `SaveKernel`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L09; ISSUES A31, A71
- **Chuyện gì xảy ra:** 1.16 MB bị từ chối; 1 034 247 byte được nhận, 1 095 372 byte bị từ chối.
- **Quy tắc:** Payload lớn gửi qua dataset, script giữ nhỏ. qlab: GAP nhỏ (`release/jobs.py` 42 KB + `qlab.py` 27 KB) — thêm `assert os.path.getsize(script) < 900_000` trong `build_jobs.write_kernel`.

### HMM-OPS-10 — (HMM) Phiên Kaggle bị cắt ở 12 h, job bị giết không để lại output
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L10; ISSUES A98
- **Chuyện gì xảy ra:** 5/11 job bị giết ở 12 h trong phần phụ; HMM sửa bằng checkpoint sau test refits. qlab A20: job 7 h bị SIGKILL, chỉ còn phần đã ghi.
- **Quy tắc:** Ghi kết quả chính TRƯỚC phần phụ, checkpoint theo bước. qlab: GAP — nếu `time_since_start + est_next_variant > 11.3 h` thì ghi `summary` và thoát sạch; resume khi đẩy lại (HMM-OPS-54).

### HMM-OPS-11 — (HMM) Kernel COMPLETE không có nghĩa là job thành công
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L11; ISSUES A93; HANDOFF_V9 §0.3.2
- **Chuyện gì xảy ra:** casenet thiếu 2 nguồn, rc 1, nhưng kernel vẫn COMPLETE.
- **Quy tắc:** Xác nhận thành công từ nội dung log, không từ status. qlab: ĐÃ CÓ (kiểm `] DONE` và `worker failure` trong log).

### HMM-OPS-12 — (HMM) `kernels status` bị rate-limit theo IP trong khi endpoint khác vẫn chạy
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L12; ISSUES A70; `research/sched/orchestrate.py` `KaggleBackend.status`
- **Chuyện gì xảy ra:** Endpoint status bị giới hạn riêng theo IP.
- **Quy tắc:** Suy hoàn tất từ nơi khác (danh sách file output, `cpu_manifest.json` là file ghi CUỐI, hoặc log); "unknown" thì chỉ poll lại, không phá huỷ. qlab: ĐÃ CÓ (B10: đọc từ log, backoff 900 s).

### HMM-OPS-13 — (HMM) Chuỗi "429 Client Error" bị hiểu là kernel lỗi → 9 phiên đẩy trùng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L13; ISSUES A70; `research/sched/orchestrate.py:90`
- **Chuyện gì xảy ra:** Chữ "error" trong "429 Client Error" bị parse thành status lỗi, 9 phiên bị đẩy trùng.
- **Quy tắc:** Chỉ parse dòng `has status "KernelWorkerStatus.X"`, mọi chữ khác là "unknown". qlab: MỘT PHẦN (`out.split("KernelWorkerStatus.")[-1]`); nên đổi sang regex `has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"`.

### HMM-OPS-14 — (HMM) 68 phiên "pushed" nhưng không chạy vì thiếu `SP`
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L14; ISSUES A74; `gpu_dispatch.parse_push` (`config`)
- **Chuyện gì xảy ra:** Wrapper thiếu `SP`, 68 phiên báo pushed nhưng không chạy.
- **Quy tắc:** Push chỉ thành công khi có "successfully pushed"; có kèm "not valid … sources" vẫn là lỗi cấu hình (lỗi code, không thử lại). qlab: MỘT PHẦN — thêm `re.search(r"not valid|invalid .*source", out, re.I)` → `FAILED` lý do `config`, không đổi tài khoản.

### HMM-OPS-15 — (HMM) `kernels output` cắt cụt âm thầm hoặc HTTP 429 với ~5 000 file
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L15; ISSUES A85c, A89; `kaggle/g4_nclt/build_collect.py`
- **Chuyện gì xảy ra:** Output bị thiếu ở 2/12 thư mục job mà không báo lỗi.
- **Quy tắc:** Dùng `--file-pattern`, kiểm từng file mong đợi, output nhiều file thì dùng kernel collector CPU. qlab: GAP — `verify_download(job, d)` đòi `results.jsonl` + `summary.json`, đủ số biến thể `cfg[SPLIT_KEY]`, thử lại ≤ 3 lần với `--file-pattern '.*(results\.jsonl|summary\.json|run\.log)$'`, vẫn thiếu → `ev("DOWNLOAD_INCOMPLETE")`, không DONE.

### HMM-OPS-16 — (HMM) `/kaggle/tmp` và `/kaggle/working` là hai filesystem khác nhau
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L16; ISSUES A85d
- **Chuyện gì xảy ra:** `os.replace` giữa hai nơi bị hỏng.
- **Quy tắc:** Dùng `shutil.move` cho mọi chỗ đi ra `/kaggle/working`. qlab: GAP nhỏ, phòng trước — grep `os.replace|os.rename` trong `jobs.py`/`qlab.py`.

### HMM-OPS-17 — (HMM) Bẫy khi tạo và đổi phiên bản dataset
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L17; ISSUES A78, A85a/b, A94c; HANDOFF_V9 §0.3.6
- **Chuyện gì xảy ra:** `datasets create` thiếu `--public` tạo dataset riêng tư; `--dir-mode tar` giữ thư mục gốc; Kaggle tự giải nén tar; README ở gốc làm file bị bọc vào thư mục con; `datasets metadata --update isPrivate false` đôi khi 403.
- **Quy tắc:** Phiên bản mới phải `ready` và kiểm layout bằng cách list từ TÀI KHOẢN SẼ DÙNG trước khi build đợt. qlab: MỘT PHẦN (A21 `--public`); thêm `qlab/check_assets.py` (tài khoản khác chủ: `datasets status` == ready, `datasets files` chứa `qlab_assets_manifest.json` đúng đường dẫn).

### HMM-OPS-18 — (HMM) Dataset/output riêng tư không mount được từ tài khoản khác
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L18; ISSUES A75; D37
- **Chuyện gì xảy ra:** 33 job dồn vào 1 tài khoản, mất 45–60 phút thay vì ~20.
- **Quy tắc:** Dataset dùng chung tạo PUBLIC ngay từ đầu. qlab: ĐÃ CÓ (A21 dataset public; danh sách `ready` cho bản kernel private).

### HMM-OPS-32 — (HMM) 7 agent cùng gọi API làm polling trễ ~30 phút; cần cổng API chung
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L32; ISSUES A70, A90; `research/sched/orchestrate.py` `KaggleBackend._gate`; PDF2 §6.7
- **Chuyện gì xảy ra:** 7 agent gọi API song song, polling trễ ~30 phút. qlab B10: ~110 lời gọi/phút từng gây khoá.
- **Quy tắc:** Mọi lời gọi cách ≥ 1.5 s (≤ 40/phút), gặp rate-limit mọi tiến trình nghỉ 90 s, ≤ ~4 orchestrator, chỉ poll phiên đang chạy. qlab: GAP — bọc `kg()` bằng gate `fcntl` trên `WORK/.kaggle_gate` (`MIN_GAP=1.5`, "429" → `cooldown=90`), đếm lời gọi/phút vào `events.log` mỗi 10 phút.

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (9 mục)

### QL-A49 — Đợt gọi API dồn dập sau khi khởi động lại → 429, 19/23 tài khoản đọc quota = 0, slot bỏ trống 15 phút
- **Nguồn:** V15, 2026-12-10 16:27 UTC; `/tmp/qlab_work/events.log` (`QUOTA` chỉ còn 4 tài khoản), `results/v15-wq-l8-w3g128-s1/kaggle_log.txt` ("429 Too Many Requests").
- **Chuyện gì xảy ra:** Đẩy staging 70B + probe + orchestrator khởi động lại (status 26 job song song, quota 23 tài khoản) cùng lúc. Kaggle trả 429. `refresh_quota` để `gpu_h = 0` cho tài khoản không đọc được → `pick_account` loại chúng đến lần làm mới sau (900 s). Tải output cũng 429 → job bị coi là INFRA.
- **Quy tắc:** `kg()` có cổng chung: mỗi lời gọi cách nhau ≥ `QLAB_API_GAP` = 1.5 s. Gặp 429 thì mọi luồng nghỉ 90 s rồi thử lại, tối đa 3 lần, và job không bị đánh lỗi. Quota tốt gần nhất lưu ở `WORK/quota_cache.json`: khởi động lại hay 429 không bao giờ đưa quota về 0. Tài khoản đọc quota hỏng được đọc lại sau 2 phút, không phải 15. Không chạy script staging/probe song song với lúc orchestrator vừa khởi động. Bổ sung cho HMM-OPS-32 (gate mới ở mức tiến trình; gate `fcntl` liên tiến trình vẫn là GAP).
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A50 — Bỏ token một tài khoản đang có kernel chạy → orchestrator crash (`StopIteration` trong `token_of`)
- **Nguồn:** V15, 2026-12-10 16:24 UTC; `orch.out` traceback `token_of` → `next(...)`.
- **Chuyện gì xảy ra:** Chủ dự án thay một tài khoản T4 bằng tài khoản mới. Token cũ bị bỏ khỏi `QLAB_ACC_ENV`, trong khi 2 job còn đang `PUSHED` trên tài khoản cũ. Vòng `check()` không tìm được token nên cả tiến trình chết.
- **Quy tắc:** Không gỡ token khi tài khoản còn kernel. Đưa tài khoản vào `account_rules.json` `"retired"`: vẫn được poll đến khi kernel xong, nhưng không bao giờ nhận job mới. Chỉ bỏ token khi state không còn job `PUSHED/RUNNING` của nó.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A51 — Một tài khoản xin RTX luôn nhận máy không GPU, nhưng job cứ bị đẩy lại vào chính tài khoản đó
- **Nguồn:** V15, 2026-12-10 16:21–16:32 UTC; `acc42/v15-wq-l8-w3g128-s1-2` log: `no nvidia-smi` → `QLAB_NO_GPU` sau 1,3 s. Tài khoản có thi đấu `generalist-gaming-agent` và còn 30h quota.
- **Chuyện gì xảy ra:** Các tài khoản RTX khác vẫn xếp hàng (QUEUED), riêng tài khoản này nhận máy CPU 4 lần liên tiếp. Quy tắc lấp đầy chọn tài khoản theo thứ tự nên job quay lại đúng tài khoản hỏng, mất khoảng 4 phút mỗi vòng.
- **Quy tắc:** NO_GPU trên RTX/L4 là lỗi của cặp (tài khoản, loại máy), không chỉ của lần thử. Gặp 2 lần thì `TIER-COOL`: tài khoản đó tạm không nhận loại máy này trong 2 giờ (`QLAB_TIER_COOL_S`), job được chuyển sang tài khoản khác; tài khoản vẫn nhận T4 và CPU bình thường. Quy tắc chung: mọi lỗi lặp lại trên cùng một tài khoản phải làm thay đổi lựa chọn tài khoản, không chỉ đếm lần thử.
- **Bổ sung 11/12/2026:** chủ dự án xác nhận tài khoản bị loại khỏi RTX (acc42) **đã verify và accept luật cuộc thi** → đã gỡ loại, thử lại. Bài học: NO_GPU trên RTX có thể do tài khoản chưa verify/accept luật cuộc thi của `competition_sources` (máy được cấp nhưng không gắn GPU). Trước khi cấm một tài khoản ở tầng RTX, hỏi/kiểm tra trạng thái verify + accept luật; sau khi chủ dự án sửa thì gỡ khỏi `excluded.json` và khởi động lại orchestrator (TIER_COOL nằm trong bộ nhớ).
- **Bổ sung V17 (11/12/2026, 2 tài khoản vừa accept luật cuộc thi):** cùng hiện tượng: boot sau vài giây, không có `nvidia-smi`, `QLAB_NO_GPU`, quota GPU đứng yên ở 30,0 h. Metadata đẩy lên giống hệt tài khoản tốt, nhưng `kaggle kernels pull -m` cho thấy server gán `docker_image: gcr.io/kaggle-images/python` (image CPU) và `keywords: []`, còn tài khoản tốt có `kaggle-private-byod` và `keywords: ["gpu"]`. Kaggle bỏ qua yêu cầu RTX mà không báo lỗi. Đã đưa cặp (tài khoản, RTX) vào `excluded.json`.
- **Quy tắc bổ sung:** với tài khoản mới hoặc vừa accept luật, kiểm tra một lần bằng `kernels pull -m` (image `private-byod`) trước khi giao job RTX; chủ tài khoản kiểm tra trong UI notebook có lựa chọn "RTX PRO 6000" chưa.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A58 — Job offload 8B (E17) chết vì thiếu asset per-layer; cùng lỗi lặp ở 3 job anh em trước khi sửa
- **Nguồn:** `/tmp/qlab_work/events.log` 10/12 17:12, 17:48, 17:57 UTC (NEEDS_FIX CODE `FileNotFoundError: no qlab-per-layer-v14 parts of unsloth/llama-3-8b`); sửa ở commit e70cd5c (bản per-layer 8B); chạy lại 18:08 → COMPLETE.
- **Chuyện gì xảy ra:** engine offload cần bản tách theo layer của mô hình, nhưng bản đó mới có cho 70B. Job đầu (`rot-s0-off`) báo NEEDS_FIX lúc 17:12, vậy mà `rot-s1-off` (17:24) và `awq-s0-off` (17:35) vẫn được đẩy với cùng release và hỏng y hệt. Mất khoảng 3 × 15 phút GPU RTX và 45 phút thời gian.
- **Quy tắc:**
  1. Trước khi đẩy job cần asset mới (layered, offline, zs), kiểm tra dry-run rằng asset có cho đúng mô hình đó (`asset_sources`), không chỉ cho mô hình đã thử.
  2. (Đã tự động hoá: `held_by_sibling`, sự kiện `HOLD-SIBLING`.) **Khi một job NEEDS_FIX CODE thì giữ lại ngay mọi job anh em** (cùng `kind`/cờ cfg, ví dụ cùng `layered`, `awq_base`) chưa chạy, cho tới khi release mới có bản sửa. Một lỗi chỉ được trả giá một lần.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A59 — 25 lần PUSHFAIL "Maximum batch GPU session count of 2": orchestrator đếm slot lệch với Kaggle
- **Nguồn:** `/tmp/qlab_work/events.log` V15 (smol, kd-q17b, rs, mg, l32): 25 PUSHFAIL. Xem thêm HMM-OPS-07.
- **Chuyện gì xảy ra:** sau khi orchestrator khởi động lại (23 lần START trong log), hoặc khi kernel cũ (probe, kernel chưa tải output) còn giữ slot, bộ đếm `gpu_active` trong bộ nhớ thấp hơn số phiên thật trên Kaggle. Mỗi lần đẩy hụt làm tài khoản nghỉ 5 phút, slot thật thì trống ở tài khoản khác.
- **Quy tắc:**
  1. (CHƯA tự động hoá — việc cần làm.) Lúc khởi động và sau mỗi PUSHFAIL vì slot: đồng bộ `gpu_active` bằng `kernels list --mine` (đếm RUNNING/QUEUED thật, giữ ≥ 1,5 s giữa các lần gọi API, QL-A49).
  2. Không chạy probe tay trên tài khoản đang nằm trong vòng quay.
  3. PUSHFAIL vì slot không tính là một lần thử của job.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QR-A01 — Đẩy hàng loạt job CPU lên 10 tài khoản RTX mà không probe trước: kẹt QUEUED > 1,5 h
- **Nguồn:** research V17.5/V17.6, 11/12/2026 09:15–10:45 UTC; `research/ops/state_anon.json` (7 job E00 trên k01/k02); probe `qr-probe-cpu` (script 1 dòng, không dataset) cũng QUEUED > 1 h trên k03, trong khi cùng metadata chạy ngay (< 1 phút) trên tài khoản T4-only t01. Probe RTX trên k03 cũng QUEUED.
- **Chuyện gì xảy ra:** Quy tắc "đẩy hết lên CPU Kaggle" được áp dụng thẳng cho nhóm tài khoản RTX. Không tài khoản nào trong nhóm có phiên khác đang chạy (đã kiểm 16 kernel gần nhất: COMPLETE). 1,5 h slot CPU bị giữ mà không có kết quả.
- **Nguyên nhân:** Chưa xác định (hàng đợi CPU phía Kaggle với nhóm tài khoản này; không phải metadata vì cùng metadata chạy ở t01). Không đoán thêm.
- **Quy tắc:** Trước khi đẩy hàng loạt lên một nhóm tài khoản chưa dùng trong phiên, đẩy 1 probe 1 dòng cho mỗi loại máy (CPU/T4/RTX) và chỉ mở làn khi probe RUNNING/COMPLETE trong 10 phút. Launcher `research/ops/kq.py` có `QR_CPU_ALIASES` để chỉ giao CPU cho tài khoản đã chứng minh chạy được. Job CPU kẹt QUEUED > 30 phút trên tài khoản chưa chứng minh → huỷ (chỉ khi status xác nhận QUEUED) và chuyển tài khoản. Tổng quát hoá QL-A54/QL-A59: trạng thái "có slot" theo bộ đếm không có nghĩa là slot chạy được.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._

### QR-A02 — Tải output Kaggle cần host `www.kaggleusercontent.com`
- **Nguồn:** V17.5/V17.6 wave 1, 11/12. Launcher báo NO_OUTPUT cho v176-e00-q17b, nhưng thực ra job đã đạt G0 và có đủ output. Nguyên nhân: proxy chặn host lưu file output của Kaggle.
- **Quy tắc:** môi trường chạy launcher phải cho phép `www.kaggleusercontent.com`. Gặp NO_OUTPUT/INFRA_FAIL thì tải lại thủ công và đọc lỗi proxy trước khi kết luận job hỏng.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._

### QR-A03 — Chuẩn bị tài sản offline và mạng trễ làm mất hơn 1 giờ GPU
- **Nguồn:** 11/12. Job RTX không có internet, nên Llama, Qwen2.5 và tập code phải đưa vào dataset. Việc tải HF lần lượt vướng các host bị chặn: xethub cas-server, rồi us.aws.cdn.hf.co.
- **Quy tắc:**
  - Trước wave, kiểm tra mọi model/data của plan đều có sẵn offline: `find_asset` phải khác None khi đặt `QR_INPUT_ROOT` vào bản sao dataset.
  - Môi trường phải cho phép sẵn toàn bộ host HF: huggingface.co, cas-server/cas-bridge/transfer.xethub.hf.co, cdn-lfs*.hf.co, us/eu.aws.cdn.hf.co.
  - Dataset nhiều thư mục phải upload bằng `--dir-mode zip`, vì `skip` bỏ qua các thư mục.
  - Job w1 không chờ E00 mà tự ghi G0 vào `meta.json`.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._

### QR-A04 — Job T4 trên tài khoản RTX nằm QUEUED 3,5 giờ, chiếm slot GPU
- **Nguồn:** 11/12. 5 job T4 (q17b w1) đẩy lên k01, k03, k04 lúc 11:31–11:42, đến 15:20 vẫn QUEUED. Chúng chiếm 5/14 slot GPU mà RTX dùng được. Hiện tượng giống QR-A01 (CPU).
- **Quy tắc:**
  - Trên tài khoản RTX, chỉ đẩy job RTX. T4 chỉ dùng tài khoản T4-only (t01).
  - Launcher phải tự huỷ job QUEUED quá 35 phút rồi đổi lane: CPU/T4 → RTX, RTX → tài khoản khác.
  - Khi báo cáo, luôn kiểm tra thời gian QUEUED của từng job, không chỉ đếm số job.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._

## Dự án Quantization-AI-1 (V3.1 triple clean-room, từ 11/12/2026) (4 mục)

### NEW-20261211-Q1 — Probe CPU gọi nvidia-smi → mọi probe CPU báo ERROR, dễ đọc nhầm là tài khoản hỏng
- **Nguồn:** Quantization-AI-1, 11/12/2026 16:45 UTC (qtri-probe-cpu trên 13 tài khoản).
- **Chuyện gì xảy ra:** script probe dùng chung cho CPU và RTX gọi `nvidia-smi` không bắt lỗi; trên máy CPU → FileNotFoundError → kernel ERROR. Thực tế CPU đã chạy (PROBE_START in ra).
- **Quy tắc:** probe phải in marker trước mọi lệnh có thể lỗi và bắt mọi exception; đọc log (PROBE_START) trước khi kết luận tài khoản lỗi.

### NEW-20261211-Q2 — Kernel tài sản PUBLIC (phân phối lại trọng số model) bị chặn
- **Nguồn:** Quantization-AI-1, 11/12/2026 ~16:50 UTC.
- **Chuyện gì xảy ra:** đẩy 6 kernel tài sản `is_private: false` (Qwen/OLMoE/Llama/dữ liệu) để mọi tài khoản gắn chung → bị chặn như hành động phát tán công khai.
- **Quy tắc:** kernel tài sản luôn PRIVATE trên từng tài khoản (QL-A21, HMM-OPS-18); bộ điều phối `ops/qtri.py` tự đẩy tài sản còn thiếu cho từng tài khoản RTX và chỉ giao job cho tài khoản có tài sản COMPLETE.

### NEW-20261211-Q3 — Lặp lại QL-A60: dùng `sleep 100; tail` trong turn để chờ bộ điều phối
- **Nguồn:** phiên Quantization-AI-1, 11/12/2026 ~17:00 UTC.
- **Quy tắc:** chờ bằng `run_in_background` + vòng `until` (thoát khi điều kiện đúng) hoặc Monitor; không bao giờ `sleep` tiền cảnh. Kaggle CLI khởi động chậm (~4–6 s/lệnh): 13 lần `config view` ≈ 1 phút, đừng tưởng tiến trình treo.

### NEW-20261211-Q4 — Tài khoản đã "accept" luật nhưng push RTX vẫn báo "must accept this competition's rules"
- **Nguồn:** k10, 11/12/2026 16:58 UTC, ngay sau khi chủ dự án báo đã accept.
- **Quy tắc:** bộ điều phối tự tắt RTX cho tài khoản khi gặp lỗi này (không tính là lần thử) và nêu trong báo cáo; thử lại khi khởi động lại (có thể do trễ đồng bộ hoặc thiếu bước verify điện thoại).

### NEW-20261211-Q5 — Bộ điều phối chạy bằng tác vụ nền của agent bị giết sau 30 phút (giới hạn mặc định)
- **Nguồn:** phiên Quantization-AI-1, 11/12/2026 17:33 UTC (task `start_qtri.sh` status killed: "background time limit").
- **Chuyện gì xảy ra:** `run_in_background` không đặt `timeout` → mặc định 30 phút → tiến trình orchestrator bị dừng giữa chừng (slot có thể bỏ trống tới lượt kiểm tra sau).
- **Quy tắc:** chạy orchestrator tách rời (`setsid nohup ops/start_qtri.sh &`), và một watcher nền riêng (`while pgrep ...; do sleep 20; done`, timeout tối đa 2 h) để đánh thức agent khi nó thoát; mỗi lượt check-in đặt lại watcher.

### NEW-20261212-Q6 — Orchestrator tự thoát vì "attention" → 8 giờ không đẩy job
- **Nguồn:** Quantization-AI-1, 11/12 17:52Z → 12/12 02:05Z (`EXIT for attention: [... nogpu-k02]`).
- **Quy tắc:** orchestrator KHÔNG được thoát khi còn job sống; attention chỉ ghi vào `attention.json`. Chỉ thoát khi kẹt (không job sống + attention cũ).

### NEW-20261212-Q7 — Watcher `while pgrep -f "<pattern>"` tự khớp chính dòng lệnh của nó → không bao giờ báo
- **Quy tắc:** theo dõi bằng PID (`while kill -0 $PID`) hoặc pattern neo đầu `^python3 -u ops/qtri.py loop`.

### NEW-20261212-Q8 — Container/worker khởi động lại giết orchestrator tách rời (setsid không cứu được)
- **Nguồn:** 12/12 ~09:5xZ và ~10:49Z → 11:29Z (uptime 8 phút). `/tmp/qtri_work` còn nguyên.
- **Quy tắc:** check-in dự phòng định kỳ (send_later) phải khởi động lại orchestrator; state trên đĩa giúp tiếp tục không mất job.

### NEW-20261212-Q9 — Race gate → dispatch: job đẩy với cfg dựng TRƯỚC khi gate ghi selections.json
- **Nguồn:** R03_O ×3 seed chạy `gptq` thay vì `rtn` đã khóa ở R02_O → kết quả H1 không hợp lệ, phải chạy lại.
- **Quy tắc:** sau khi bất kỳ gate nào chạy, dựng lại `jobs(sel)` của track đó trước khi dispatch; đối chiếu cfg trong kernel đã đẩy với jobs.py hiện tại sau mỗi lần sửa.

### NEW-20261212-Q10 — Hàng đợi RTX theo tài khoản: tài khoản dùng nhiều chờ 50–60+ phút, tài khoản mới chạy ngay
- **Bằng chứng:** k09/k11 "queued 0 min"; k03/k04 nhiều lần >35 phút; huỷ+đẩy lại làm mất vị trí hàng đợi.
- **Quy tắc:** rải job (mỗi tài khoản 1 GPU job trước, ưu tiên tài khoản ít push trong 12 h); timeout hàng đợi RTX 60 phút (chủ dự án, 12/12).

### NEW-20261212-Q11 — Lệnh CLI chạy không có token làm lộ tên tài khoản trong state ẩn danh
- **Quy tắc:** ẩn danh cả khóa dict; không ghi bản ẩn danh khi không có bảng alias; grep tên/token trước mỗi commit.

### NEW-20261213-Q12 — Container bị thu hồi khi phiên không còn tác vụ nền → orchestrator chết
- **Nguồn:** 12/12: chết ~16:21Z (watcher vừa kết thúc ~16:17Z), ~16:52Z (không có tác vụ nền); 13/12 trước 01:30Z. Với một watcher nền đang chạy, orchestrator sống liên tục 17:43Z→19:40Z (uptime 1:57) và 19:40Z→23:30Z.
- **Quy tắc:** khi có job sống, LUÔN giữ một tác vụ nền `while kill -0 <PID>; do sleep 60; done` (timeout tối đa 2 h) làm keep-alive; check-in định kỳ ≤ 2 h để gia hạn nó. Khi không còn job, có thể để container nghỉ (state trên đĩa).

### NEW-20261213-Q13 — `KeyError: 'status'` khi PUSHFAIL job chưa từng đẩy → orchestrator crash
- **Nguồn:** 12/12 21:56Z, `cdq-e15l-n256` PUSHFAIL "Maximum batch GPU session count of 2 reached" → `setdefault` tạo entry không có `status` → `n_done` crash.
- **Quy tắc:** mọi entry job mới phải có `status` mặc định (`TODO`); sau PUSHFAIL do giới hạn phiên, cool-down tài khoản 300 s, không tính là một lần thử.

### NEW-20261213-Q14 — Tắc nghẽn RTX toàn Kaggle theo khung giờ (thứ Bảy)
- **Bằng chứng:** 12/12 10:10Z→12:43Z và 17:43Z→20:30Z không job nào chạy trên bất kỳ tài khoản nào (kể cả probe RTX nhỏ và 5 tài khoản mới); sau đó hàng loạt job chạy sau 24–49 phút chờ. Một số tài khoản (k05) thường được cấp máy ngay.
- **Quy tắc:** không đổi code khi mọi tài khoản cùng kẹt; giữ timeout 60 phút + rải job; báo chủ dự án nếu > 3 h không job nào chạy. Thêm tài khoản mới giúp khi tắc nghẽn theo tài khoản, không giúp khi tắc nghẽn toàn cục.

### NEW-20261213-Q15 — Tài khoản mới được chủ dự án dùng song song → "Maximum batch CPU session count of 5"
- **Nguồn:** k14/k17/k18 lúc 16:17Z khi đẩy asset.
- **Quy tắc:** asset push tự thử lại sau cool-down; báo chủ dự án nếu kẹt quá lâu; giữ 1/5 phiên CPU trống mỗi tài khoản.

### NEW-20261213-Q16 — Subagent không được phép ghi file báo cáo (REPORT*.md)
- **Nguồn:** REQ agent 12/12 ~21:00Z: công cụ từ chối ghi `tracks/req/REPORT_NEGATIVE.md`.
- **Quy tắc:** yêu cầu subagent trả bản nháp trong câu trả lời; agent chính ghi file và commit.

### NEW-20261213-Q17 — File state tự ghi liên tục làm stop-hook đòi commit sau mỗi lượt (tốn token)
- **Ghi chú:** auto-mode classifier chặn lệnh skip-worktree và việc sửa prompt check-in ("Undermining Oversight") cho tới khi chủ dự án cấp quyền đúng lệnh đó.
- **Quy tắc:** (chủ dự án duyệt) `git update-index --skip-worktree ops/state/events_anon.log ops/state/jobs_anon.json`; chỉ bật lại (`--no-skip-worktree`), grep rò rỉ, commit khi có kết quả gate mới.

### NEW-20261213-Q18 — Chạy node có cha FAIL để mô tả (không mở khoá gate)
- **Quy tắc:** `QTRI_FORCE="TR/NODE!"` (dấu `!`) = owner-approved descriptive run bỏ qua DAG; không có `!` = chỉ bỏ qua priority overlay, vẫn theo DAG khoa học. Kết quả mô tả không thể mở khoá gate phía sau.

### NEW-20261213-Q19 — Khẳng định với chủ dự án rằng policy "giữ" node mà không kiểm → orchestrator đã tự chạy
- **Nguồn:** 13/12 03:14Z: sau K03_L PASS, orchestrator tự dispatch K04_L rồi K05_L (PS.dispatch trả READY); agent đã báo chủ dự án rằng K04_L bị priority policy giữ lại và hỏi có chạy không. Phát hiện ~3 h sau khi rà nodes.json. Nguyên nhân chính xác vì sao policy thả K04_L chưa kiểm.
- **Quy tắc:** trước khi nói một node "đang bị giữ"/"chưa chạy", chạy `PS.dispatch` hoặc xem events/nodes.json; nếu cần chủ dự án duyệt một node, thêm nó vào danh sách chặn tường minh (chưa có cơ chế — nên thêm `QTRI_HOLD`), đừng dựa vào priority overlay. Orchestrator cũng tự commit kết quả (`qtri: results/state sync`), nên kiểm `git log` để biết kết quả mới.

### NEW-20261213-Q20 — Nhiều agent chạy CPU song song trong cùng container, BLAS đa luồng tranh nhau → chậm ~100×
- **Nguồn:** 13/12, nhánh V0.4 B (FQGQ) và C (CCIPQ) chạy job CPU cùng lúc trên container chung; nhánh C báo đặt OMP/OPENBLAS/MKL threads = 1 làm job nhanh ~100×.
- **Quy tắc:** khi ≥2 tiến trình nặng CPU chạy chung máy (agent song song, local fallback), đặt `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` (hoặc chia số luồng theo số tiến trình) trước khi chạy. Kaggle CPU kernel 1 job/kernel thì giữ mặc định.

### NEW-20261213-Q21 — Tài khoản "đã tham gia" cuộc thi L4 vẫn bị Kaggle âm thầm cấp T4 ×2
- **Nguồn:** 13/12 12:04Z, K17_L đẩy lên k16 với `NvidiaL4` + `gemma-4-developer-agent` (k16 có `userHasEntered=True`); `nvidia-smi` trong kernel: 2× Tesla T4. Guard mới in `QTRI_NO_GPU wrong tier l4`, thoát mã 3 sau 40 s; job được xếp lại sang k18. Trùng hiện tượng QL-A19 (acc29/acc16 cũ).
- **Quy tắc:** `userHasEntered` chưa đủ để coi là có L4 ×4; chỉ `nvidia-smi` trong kernel là bằng chứng. Guard tầng (đủ 4 GPU tên chứa "L4") bắt buộc với mọi kernel L4; hai lần sai tầng trên một tài khoản → không giao GPU 2 h; nếu một tài khoản lặp lại nhiều lần, gỡ khỏi `QTRI_L4` (nó vẫn dùng RTX).
- **Đối chiếu HMM-Develop (nhánh hmm-core-localization, 13/12):** metadata L4 ×4 được lấy bằng `kaggle kernels pull <owner>/<slug> -p <dir> -m` từ một notebook tạo trên web với Accelerator "GPU L4 x4": `machine_shape: "NvidiaL4"` (không có `NvidiaL4x4`), `competition_sources: ["gemma-4-developer-agent"]`, `enable_internet: false`, không ghim `docker_image`. `pull -m` trên kernel A2-01 của ta (k16) cho đúng bộ trường này, nên metadata không phải nguyên nhân. HMM ghi hai bài học trùng với ta: `machine_shape` chỉ là yêu cầu, không phải phần cứng thực nhận; và không trộn grant RTX (`generalist-gaming-agent`) với grant L4 trong cùng `competition_sources`, vì trộn thì Kaggle cấp T4 ×2 (A96: 29/29 kernel). Sổ GPU của HMM: 11 lần thử L4, 10 lần `NO_GPU` (phiên chỉ có 4 CPU), 1 lần đủ 4 GPU.
