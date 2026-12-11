# A_OPS — Bài học vận hành từ HMM-Develop để áp dụng cho Quantization-AI (qlab)

- Nguồn: `/home/user/hmm-develop`, nhánh `origin/hmm-core-localization`, commit `40911ff`. Chỉ đọc, không sửa gì.
- Đích: `/home/user/Quantization-AI-/experiments/qlab/`. Trong file này, đường dẫn `qlab/...` tính từ `experiments/`.
- Đã đối chiếu với `experiments/LESSONS_LEARNED.md` (A1–A21, B1–B13) và `experiments/hmm_ref/`.
- Đường dẫn nguồn HMM ghi tương đối theo gốc repo HMM. Mã A/D là mã trong `research/ISSUES.md` và `research/DECISIONS.md` của HMM.
- Quy ước mục "Áp dụng":
    - **ĐÃ CÓ**: qlab đã làm.
    - **MỘT PHẦN**: qlab làm chưa đủ.
    - **GAP**: qlab chưa có; kèm thay đổi cụ thể.
    - **N/A**: không áp dụng.

---

## PHẦN 1 + 2. Danh mục bài học (đánh số liên tục, xếp theo nhóm)

### 1. Cơ chế nền tảng Kaggle

**L01. Tầng GPU do cặp `machine_shape` + `competition_sources` quyết định**
- Quy tắc:
    - RTX PRO 6000 = `NvidiaRtxPro6000` + `["generalist-gaming-agent"]`.
    - L4×4 = `NvidiaL4` + `["gemma-4-developer-agent"]`. Tên `NvidiaL4X4` không tồn tại.
    - T4×2 = `NvidiaTeslaT4`, không kèm competition.
    - Thiếu grant thì Kaggle âm thầm cấp T4 (hoặc CPU).
- Bằng chứng:
    - `research/handoff_v4/07_HA_TANG_VA_QUY_TAC.md` §tầng GPU.
    - `research/sched/gpu_dispatch.py` (`TIERS`).
    - `research/sched/gpu_ledger.jsonl`.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**. `qlab/orchestrate.py` `STAGES` (A18 trong LESSONS_LEARNED).

**L02. Metadata chỉ được mang đúng MỘT grant của tầng đích**
- Quy tắc:
    - Khi đổi tầng, phải xoá mọi grant của các tầng khác rồi mới thêm grant mới.
    - Metadata mang hai grant thì Kaggle cấp T4×2.
- Bằng chứng:
    - ISSUES A96: 29/29 kernel "RTX" chạy trên 2×T4.
    - Nguyên nhân: `kaggle/l4x4/build.py` ghi sẵn grant L4, rồi `stage()` NỐI THÊM grant RTX thay vì thay thế.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - `qlab/build_jobs.write_kernel` dựng metadata mới mỗi lần, nên hiện chưa dính lỗi này.
    - Còn thiếu:
        - Test trong `test_qlab.py`: với mỗi tầng trong `STAGES`, `kernel-metadata.json` có `competition_sources` == đúng `[grant]` hoặc `[]`, và `machine_shape` đúng tầng.
        - Assert cùng nội dung ngay trong `push()` trước khi gọi `kernels push`.

**L03. Sau khi push, kiểm lại metadata trên server và GPU thật trong log**
- Quy tắc:
    - Với kernel đầu tiên của mỗi builder mới hoặc mỗi đợt GPU: chạy `kernels pull -m` rồi so `machine_shape` + `competition_sources` với tầng đích.
    - So tầng đã xin với `gpu_names` thật nhận được.
    - Loại trừ lỗi code của mình trước khi đổ cho Kaggle.
- Bằng chứng:
    - `AGENTS.md` §4, "Lesson A96".
    - ISSUES A96: `kernels pull -m` cho thấy hai competition.
- Áp dụng cho Quantization-AI: **GAP**.
    - Thêm `verify_pushed(job)` trong `qlab/orchestrate.py`: chạy cho lần push đầu của mỗi (tầng, phiên orchestrator), gọi `kernels pull -m <ref> -p tmp`, so metadata, ghi `ev("META_MISMATCH ...")` và dừng tầng đó nếu lệch.
    - Ghi `gpu_seen` (đã có trong `orchestrator_meta.json`) vào ledger (L34) để đối chiếu tầng xin với tầng được cấp.

**L04. Kernel có grant cuộc thi + `enable_internet: true` bị `400 Bad Request` khi `SaveKernel`**
- Bằng chứng:
    - `research/data/G1_NEW_DATA.md` dòng 72–75: L4 + grant + internet bị từ chối, cùng kernel trên T4 thì được nhận.
    - Đã gặp lại trong qlab A20(3).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**.
    - A21: assets offline.
    - `offline_ok()` → `ONLINE-ONLY` nhảy sang T4.

**L05. API không chấp nhận được luật competition**
- Quy tắc:
    - Chỉ đọc được `userHasEntered`; chấp nhận luật phải làm trên web.
    - Lỗi "must accept rules" loại cặp (tài khoản, tầng) vĩnh viễn và không tính là một lần thử.
- Bằng chứng: ISSUES A65; `gpu_dispatch.parse_push` → `no_rules`, `SlotBook.mark_no_rules`.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**. `excluded.json`, `STATIC_EXCL`, A19.

**L06. Khoảng 10% phiên RTX/L4 lên máy không có GPU; một số tài khoản luôn như vậy**
- Quy tắc:
    - Guard GPU là lệnh đầu tiên: in `GPU_OK <names> <count>` hoặc `NO_GPU`, rồi `exit 97`.
    - Guard ghi `/kaggle/working/gpu_guard.json`.
    - NO_GPU là lỗi hạ tầng: đẩy lại.
- Bằng chứng: `kaggle/gpu_guard.py`; ISSUES A82, A91a, A94a, A96.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Đã có guard `QLAB_NO_GPU` → `exit 3` trong header `build_jobs.py`, cùng `nogpu.json` và strike T4.
    - Còn thiếu:
        - (a) Guard không kiểm SỐ GPU mong đợi. Thêm `QLAB_EXPECT_GPUS` (RTX ≥ 1, L4 = 4, T4 = 2). Nhận ít GPU hơn → in `QLAB_GPU_SHORT` và để orchestrator coi là lỗi hạ tầng (sẽ chạy chậm gấp 2–4 lần).
        - (b) Không có file marker. Ghi `gpu_guard.json` {names, count, t} vào `/kaggle/working` để phân loại lỗi hậu kiểm (L29) và để ledger lấy tên GPU.

**L07. Mỗi tài khoản tối đa 2 phiên GPU batch, tính chung RTX + L4 (+ T4)**
- Quy tắc:
    - Lỗi push "Maximum batch GPU session count" chỉ là hết slot, không phải lần thử thất bại.
    - Xử lý: tài khoản nghỉ 300 s, job chuyển sang tài khoản khác.
- Bằng chứng: ISSUES A83, A90 (~60 lần push hỏng vì tranh slot); `gpu_dispatch.parse_push` → `gpu_limit`, `SlotBook.cooldown`.
- Áp dụng cho Quantization-AI: **GAP**.
    - (a) `MAX_GPU_PER_ACC` mặc định là 1, phụ thuộc biến môi trường (B4). Đổi mặc định thành 2 trong code, không để phụ thuộc biến môi trường.
    - (b) `push()` coi mọi pushfail giống nhau (cooldown 300). Tách riêng `gpu_limit`: không tăng `attempt_total`, đánh dấu tài khoản "full" đến khi một job của nó kết thúc.
    - (c) Probe hoặc kernel chạy tay chiếm slot (B3). Đếm slot thật bằng `kernels list --mine` kèm status, hoặc dùng sổ slot chung (L31).

**L08. Quota GPU 30 h/tuần/tài khoản; hết quota là nguyên nhân chính gây tồn đọng**
- Quy tắc:
    - Không nhân bản GPU "phòng hờ", chỉ nhân bản khi job thật sự chậm.
    - Khi hết quota giữa đợt, chuyển job sang CPU nếu được.
- Bằng chứng: `handoff/archive_2026-12-06/HANDOFF_V9.md` §0.3.4; ISSUES A93, A97 (151 job không được đẩy), A99f.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Đã có `refresh_quota` (900 s), chọn tài khoản nhiều quota, và `quota_stall_check`.
    - Thêm trước mỗi đợt:
        - In tổng `est_h × số GPU` của plan so với tổng quota còn lại của các tài khoản đủ điều kiện.
        - Cảnh báo nếu vượt 80%.
        - `pick_account` bỏ tài khoản có `gpu_h_remaining < est_h × 1.3 + 0.3`. Biểu thức này đã có ở một chỗ; cần áp dụng nhất quán cho mọi tầng.

**L09. Script kernel bị giới hạn khoảng 1 MiB (quá thì `400 Bad Request` ở `SaveKernel`)**
- Quy tắc: payload lớn gửi qua dataset; script giữ nhỏ.
- Bằng chứng:
    - ISSUES A31 (1.16 MB bị từ chối).
    - ISSUES A71: 1 034 247 byte được nhận, 1 095 372 byte bị từ chối.
- Áp dụng cho Quantization-AI: **GAP nhỏ**.
    - Hiện `release/jobs.py` (42 KB) + `qlab.py` (27 KB) vẫn xa giới hạn.
    - Thêm `assert os.path.getsize(script) < 900_000` trong `build_jobs.write_kernel`, để việc nhúng calib/trace/bảng sau này fail ngay khi build.

**L10. Phiên Kaggle bị cắt ở 12 h; job bị giết không để lại output**
- Quy tắc:
    - Ghi kết quả chính TRƯỚC các phần phụ.
    - Checkpoint theo bước để chạy lại không mất phần đã làm.
- Bằng chứng: ISSUES A98 (5/11 job bị giết ở 12 h trong phần phụ; sửa bằng checkpoint sau test refits).
- Áp dụng cho Quantization-AI: **GAP**. qlab A20: job 7 h bị SIGKILL, chỉ còn phần đã ghi.
    - `jobs.py`: mỗi biến thể ghi `results.jsonl` ngay khi xong (đã có). Còn thiếu:
        - (a) Mốc thời gian: nếu `time_since_start + est_next_variant > 11.3 h` thì ghi `summary` và thoát sạch, không bắt đầu biến thể mới.
        - (b) Resume: job đẩy lại đọc kết quả của lần trước (xem L54).

**L11. Kernel COMPLETE không có nghĩa là job thành công**
- Bằng chứng: ISSUES A93 (casenet thiếu 2 nguồn, rc 1, vẫn COMPLETE); HANDOFF_V9 §0.3.2.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**. Kiểm `] DONE` và `worker failure` trong log.

**L12. Endpoint `kernels status` bị rate-limit theo IP trong khi các endpoint khác vẫn trả lời**
- Quy tắc:
    - Khi bị giới hạn, đọc trạng thái hoàn tất từ nơi khác: danh sách file output (`cpu_manifest.json` là file ghi CUỐI), hoặc log.
    - Trạng thái "unknown" thì chỉ poll lại, không bao giờ phá huỷ.
- Bằng chứng: ISSUES A70; `research/sched/orchestrate.py` `KaggleBackend.status` (fallback `kernels files ... cpu_manifest.json`).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B10): đọc từ log, backoff 900 s.

**L13. Chỉ parse dòng `has status "KernelWorkerStatus.X"`; mọi chữ khác là "unknown"**
- Bằng chứng:
    - ISSUES A70: chuỗi "429 Client Error" có chữ "error" nên bị hiểu là kernel lỗi, 9 phiên bị đẩy trùng.
    - Regex trong `research/sched/orchestrate.py:90`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - `check()` dùng `out.split("KernelWorkerStatus.")[-1]`, chấp nhận được.
    - Nên đổi sang regex `has status "(?:KernelWorkerStatus\.)?([A-Za-z_]+)"` để chuỗi lạ không thành status lạ.

**L14. Push chỉ tính thành công khi có dòng "successfully pushed"**
- Quy tắc: kể cả khi có dòng đó, nếu có "not valid … sources" thì vẫn là lỗi cấu hình (lỗi code, không thử lại).
- Bằng chứng:
    - ISSUES A74: wrapper thiếu `SP`, 68 phiên "pushed" nhưng không chạy.
    - `gpu_dispatch.parse_push` (`config`).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - `push()` đã kiểm `"successfully pushed"`.
    - Thêm: `re.search(r"not valid|invalid .*source", out, re.I)` → job `FAILED` với lý do `config`, không đổi tài khoản và không thử lại.

**L15. `kernels output` cắt cụt âm thầm hoặc bị HTTP 429 khi output có khoảng 5 000 file**
- Quy tắc:
    - Dùng `--file-pattern` để chỉ lấy file cần.
    - Kiểm từng file mong đợi.
    - Output nhiều file thì dùng một kernel "collector" CPU gom lại.
- Bằng chứng: ISSUES A85c, A89 (2/12 thư mục job); `kaggle/g4_nclt/build_collect.py`.
- Áp dụng cho Quantization-AI: **GAP**.
    - `download()` gọi `kernels output -o` một lần, không kiểm.
    - Thêm `verify_download(job, d)`:
        - Phải có `results.jsonl` (hoặc `w*/results.jsonl` với job nhiều worker) và `summary.json`.
        - Số biến thể bằng `cfg[SPLIT_KEY]`.
        - Thiếu thì gọi lại với `--file-pattern '.*(results\.jsonl|summary\.json|run\.log)$'`, tối đa 3 lần.
        - Vẫn thiếu thì `ev("DOWNLOAD_INCOMPLETE")`, không đánh DONE.

**L16. `/kaggle/tmp` và `/kaggle/working` là hai filesystem khác nhau**
- Quy tắc: `os.replace` giữa hai nơi sẽ hỏng; dùng `shutil.move`.
- Bằng chứng: ISSUES A85d.
- Áp dụng cho Quantization-AI: **GAP nhỏ, phòng trước**. Grep `os.replace|os.rename` trong `jobs.py`/`qlab.py`; mọi chỗ đi ra `/kaggle/working` phải dùng `shutil.move`.

**L17. Dataset: các bẫy khi tạo và khi đổi phiên bản**
- Quy tắc:
    - `datasets create` tạo dataset riêng tư nếu không có `--public`.
    - `--dir-mode tar` giữ thư mục gốc của archive.
    - Kaggle tự giải nén file tar tải lên.
    - README ở gốc làm Kaggle bọc file vào thư mục con.
    - Phiên bản mới phải ở trạng thái `ready`, và kiểm layout bằng cách list từ TÀI KHOẢN SẼ DÙNG trước khi build đợt.
    - `datasets metadata --update isPrivate false` đôi khi không có tác dụng (403).
- Bằng chứng: ISSUES A78, A85a/b, A94c; HANDOFF_V9 §0.3.6.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - A21 có `--public`.
    - Thêm script `qlab/check_assets.py`:
        - Từ một tài khoản KHÁC chủ sở hữu, gọi `datasets status <slug>` == ready.
        - `datasets files <slug>` phải chứa `qlab_assets_manifest.json` đúng đường dẫn tương đối mà header mong đợi.
        - Chạy trước mỗi đợt có asset mới.

**L18. Output hoặc dataset riêng tư của tài khoản này không mount được từ tài khoản khác**
- Quy tắc: dataset dùng chung tạo PUBLIC ngay từ đầu (D37).
- Bằng chứng: ISSUES A75 (33 job dồn vào 1 tài khoản, 45–60 phút thay vì ~20).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**. A21 dùng dataset public; danh sách `ready` cho bản kernel private.

**L19. Slug: `_` bị đổi thành `-`; tên phải ổn định để resume**
- Bằng chứng: PDF2 §2 ("Slug dùng `-`"); `gpu_dispatch.make_slug`.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (slug sinh trong orchestrator). Nên có test: `make_slug(x) == make_slug(make_slug(x))`.

**L20. Mỗi dataset lớn gắn vào làm phiên khởi động lâu hơn (~17 phút)**
- Quy tắc: chỉ gắn dataset cần; đo `mount_s`.
- Bằng chứng: PDF2 §2 ("Chỉ gắn dataset cần"); `kaggle/cpu/build_cpu.py` (`mount_s` trong manifest).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. Một dataset assets duy nhất. Thêm `mount_s` (thời điểm script bắt đầu trừ `pushed_at`) vào ledger (L34) để thấy chi phí.

**L21. Huỷ phiên: CLI không huỷ được; SDK có `cancel_kernel_session`**
- Quy tắc:
    - Lấy session id từ redirect của `DownloadKernelOutput` (`download_zip/<id>`); cách này chạy được cả khi đang QUEUED.
    - Bộ kiểm an toàn của Claude Code có thể chặn lệnh huỷ; cần người dùng cho phép.
- Bằng chứng:
    - `research/sched/gpu_dispatch.py` (`KaggleGPU.cancel`, `session_id`).
    - HANDOFF_V9 §0.3.9; PDF2 §2 (cũ: "Kaggle không huỷ được kernel").
- Áp dụng cho Quantization-AI: **GAP**.
    - qlab đang `kernels delete -y`: mất log và output, và chưa chắc giải phóng slot ngay.
    - Thay bằng `cancel()` qua `kagglesdk` theo mẫu `hmm_ref/sched/gpu_dispatch.py` (KaggleClient dựng từ token trong tiến trình, không in token).
    - Giữ `delete` làm dự phòng.
    - Xin người dùng cho phép một lần trong chat cho thao tác huỷ.

**L22. Đọc log khi kernel ĐANG chạy được**
- Quy tắc:
    - SDK `GetKernelSessionLogsStream` (SSE) cho log trực tiếp.
    - `kernels output` của kernel đang chạy trả log một phần.
    - Nhờ đó phát hiện `GPU_OK`/`NO_GPU` trong vài giây thay vì chờ kết thúc.
- Bằng chứng: `gpu_dispatch.KaggleGPU.log(live=True)`; `automation/gpu_watch.py`.
- Áp dụng cho Quantization-AI: **GAP**.
    - qlab ghi "logs only served once it has ended", nên NO_GPU chỉ thấy khi guard đã exit, và STUCK được suy từ status.
    - Thêm `live_log()` qua SDK stream, giới hạn ≤ 1 lần mỗi job trong 3 phút đầu.
    - Thấy `GPU_OK` → `seen_output=True`, `t_gpu_ok`.
    - Thấy `QLAB_NO_GPU` → requeue ngay.

**L23. Kết quả khác nhau giữa các loại GPU và CPU**
- Quy tắc:
    - Một bảng so sánh lấy mọi ô từ cùng một cấu hình phần cứng/phần mềm.
    - Không so float bằng `==` giữa các máy.
- Bằng chứng:
    - ISSUES A84: NetVLAD trên L4 so với RTX có cosine 0.990.
    - ISSUES A48: BLAS float32 lệch ~1e-7.
    - ISSUES A68: `np.logspace` lệch 1 ulp trên CPU AMD.
    - ISSUES A72: tích float32 lệch bit theo hình dạng ma trận.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. A20 đã ép fp16 cho cùng dtype với T4. Còn thiếu:
    - Ghi `gpu_name`, `torch`, `cuda`, `dtype`, `allow_tf32` vào MỖI dòng `results.jsonl` (qua `PROV`).
    - `analyze.py` từ chối (hoặc gắn cờ) bảng trộn baseline và phương pháp chạy trên GPU khác nhau.

**L24. Tải file lớn từ HF có thể bị cắt; SHA-256 trong manifest bắt được**
- Bằng chứng: HANDOFF_V9 §0.3.7.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`assets_kernel.py`: revision + sha256).

**L25. Quy tắc 10 phút: không có output 10 phút sau push thì coi là kẹt**
- Quy tắc: huỷ rồi đẩy lại hoặc chuyển tầng.
- Bằng chứng: `HANDOFF_CCBF.md` §0.3; `gpu_dispatch._poll` (`no_output_s`, outcome `stuck`).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`NO_OUTPUT_TIMEOUT`, chỉ áp dụng khi status xác nhận QUEUED ở chặng chưa cuối).

**L26. T4×2 chỉ có 4 vCPU; job nặng CPU rơi xuống T4 chạy rất chậm**
- Bằng chứng: ISSUES A82 (V9-3: 16 job "learn"); mục OPEN "`min_vcpu` / `no_t4`".
- Áp dụng cho Quantization-AI: **GAP**.
    - Thêm trường `no_t4` / `min_vcpu` vào job trong `make_plan.py`.
    - `advance_stage` không hạ xuống T4 với job có cờ đó: giữ ở RTX/L4, hoặc `FAILED` kèm lý do.
    - Ứng viên: các job κ-calibration / sigma-delta nặng CPU (A12, B12).

**L27. Container điều phối: 4 vCPU / ~16 GB, có thể khởi động lại bất cứ lúc nào, repo clone nông**
- Quy tắc:
    - Chạy `git fetch --unshallow` trước mọi truy vết.
    - Chạy `pip install -r requirements.txt`.
- Bằng chứng: ISSUES A30, A40, A47; PDF2 §1.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. Đã có B13 (restart). Thêm `git fetch --unshallow` vào checklist và vào `release.py`: nếu `git rev-parse --is-shallow-repository` = true thì cảnh báo.

### 2. Điều phối và lập lịch

**L28. State nguyên tử; resume bằng cách chạy lại đúng lệnh cũ**
- Bằng chứng: ISSUES A79, A86, A99g (3 lần restart trong 24 h); `research/sched/orchestrate.py` (`atomic_json`, resume).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B13: `save_state` qua `os.replace`). Xem thêm L93: vị trí của `QLAB_WORK`.

**L29. Phân loại lỗi hạ tầng và lỗi code**
- Quy tắc:
    - **Lỗi hạ tầng → đẩy lại.** Gồm:
        - NO_GPU.
        - Không có output 10 phút.
        - Bị huỷ từ ngoài.
        - Máy OOM/bị kill mà không có traceback.
        - Lỗi xảy ra trước khi guard chạy.
    - **Lỗi code → dừng và ghi `ERROR.log`, không đẩy lại.** Gồm:
        - Có traceback sau `GPU_OK`.
        - `SyntaxError`.
        - rc ≠ 0 sau `GPU_OK`.
        - Hết giờ chạy.
- Bằng chứng: `gpu_dispatch.judge()` và `_end(cat="code")`; hmm_ref README điểm 4.
- Áp dụng cho Quantization-AI: **GAP (ưu tiên cao)**.
    - qlab đang: `ERROR` → `retries += 1` → đẩy lại CÙNG cấu hình, mặc định `retry_on_error=True`. A20(2) đã ghi rằng lần đẩy lại chắc chắn lặp lỗi.
    - Thêm `classify(txt)` trong `orchestrate.py`:
        - `Traceback` hoặc `Error:` sau dòng guard OK → `CODE` → `FAILED`, không thử lại, ghi `results/<id>/ERROR.log` gồm 60 dòng cuối.
        - `rc=-9`, `rc=137`, `Killed` hoặc `worker failure rc=[-9` mà không có traceback → `OOM_SUSPECT`: chỉ thử lại khi cấu hình đổi (tầng GPU lớn hơn, hoặc `nworkers//2` / `big_gpu_workers=1`), ghi `ev("OOM_SUSPECT")`; nếu không đổi được thì `FAILED`.
        - `CUDA out of memory` → `CODE_OOM` → `FAILED` (cần sửa code, A2/A10/A11).
        - Không có dòng guard OK → hạ tầng → requeue như NO_GPU.

**L30. Phân loại kết quả push theo nhóm**
- Quy tắc: `ok` / `gpu_limit` / `no_rules` / `rate` / `config` / `transient`. Với `transient`: tài khoản vào danh sách `avoid`, tối đa `MAX_PUSH_ERRORS` lần.
- Bằng chứng: `gpu_dispatch.parse_push`, `_push`.
- Áp dụng cho Quantization-AI: **GAP**. `push()` gộp tất cả thành pushfail + cooldown 300. Tách nhánh như L7 và L14:
    - `rate` → dừng mọi push trong 90 s.
    - `transient` → tài khoản vào `j["avoid"]`.

**L31. Sổ slot dùng chung giữa các tiến trình**
- Quy tắc:
    - File `$SP/gpu_slots.json` có khoá `fcntl`.
    - Mục cũ hơn 12.5 h là stale.
    - `cleanup()` chỉ giải phóng slot khi Kaggle báo trạng thái kết thúc.
    - Đếm cả VM L4 dùng cho việc CPU.
- Bằng chứng: ISSUES A83, A91b (slot bị một track khác giữ ~1 h); `gpu_dispatch.SlotBook`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Bộ đếm `gpu_active` nằm trong bộ nhớ, dựng lại khi restart: đủ nếu chỉ có 1 orchestrator.
    - Probe tay (B3) hoặc orchestrator thứ hai sẽ vượt giới hạn. Đếm thêm kernel đang chạy thật: mỗi 15 phút gọi `kernels list --mine --page-size 20` theo tài khoản; job nào không do state quản lý cũng tính vào slot.

**L32. Cổng API dùng chung giữa các tiến trình**
- Quy tắc:
    - Mọi lời gọi cách nhau ≥ 1.5 s, tức ≤ 40/phút.
    - Gặp rate-limit thì mọi tiến trình nghỉ 90 s.
    - Không chạy quá ~4 orchestrator cùng lúc.
    - Chỉ poll phiên đang chạy, backoff theo tài khoản.
- Bằng chứng: ISSUES A70, A90 (7 agent: polling trễ ~30 phút); `research/sched/orchestrate.py` `KaggleBackend._gate`; PDF2 §6.7.
- Áp dụng cho Quantization-AI: **GAP**.
    - `ThreadPoolExecutor(12)` trong `main()` bắn tới 12 lời gọi `kg()` cùng lúc. Với ~55 job, logs và status vượt ngân sách < 20 lời gọi/phút của checklist (B10: ~110/phút từng gây khoá).
    - Bọc `kg()` bằng gate `fcntl` trên `WORK/.kaggle_gate` (sao nguyên `_gate` từ `hmm_ref/sched/orchestrate.py`):
        - `MIN_GAP=1.5`.
        - Thấy "rate limit" hoặc "429" → `cooldown=90`.
    - Đếm lời gọi mỗi phút và ghi vào `events.log` mỗi 10 phút.

**L33. Poll thích ứng có ngân sách**
- Quy tắc:
    - `next_poll = max(60, min(600, 0.25 × thời gian còn lại ước tính))`.
    - Toàn cục tối đa 20–30 lần poll mỗi phút.
    - Job dài thì poll thưa lại.
- Bằng chứng: `research/sched/orchestrate.py` dòng `next_poll`; `gpu_dispatch._poll` (`min(600, 0.25*rem)`).
- Áp dụng cho Quantization-AI: **GAP**.
    - `LOG_EVERY=180` cố định cho mọi job.
    - Thay bằng `j["next_check"] = now + max(180, min(1800, 0.25*(est_h*3600 - elapsed)))`.
    - Khi đã quá `est_h`, quay về 180 s.

**L34. Ghi ledger cho mỗi lần thử**
- Quy tắc:
    - File `gpu_ledger.jsonl`, mỗi lần thử một dòng gồm: account, kernel, tier, machine, gpu_names, queue_s, run_s, outcome, reason, attempt, replica.
    - Dùng để đo tỉ lệ kẹt, thời gian chờ theo tầng, và tầng xin so với tầng được cấp.
- Bằng chứng: `gpu_dispatch._ledger`; `research/sched/gpu_ledger.jsonl` (156 dòng); A96 được chẩn đoán từ ledger.
- Áp dụng cho Quantization-AI: **GAP**.
    - B6 yêu cầu "theo dõi tỉ lệ STUCK" nhưng chưa có dữ liệu có cấu trúc.
    - Thêm `ledger(job, outcome, reason)` gọi ở mọi nhánh kết thúc trong `main()`: COMPLETE, ERROR, STUCK, REQUEUE (NO_GPU), FAILED.
    - Ghi vào `WORK/gpu_ledger.jsonl` (append + `flock`), kèm `queue_s = started_at − pushed_at` và `run_s = now − started_at`.

**L35. Nhân bản job chạy chậm (straggler)**
- Quy tắc:
    - Job chạy quá 2× trung vị (hoặc 2× `expect_min`) và không còn job nào chờ: đẩy MỘT bản sao lên tài khoản khác.
    - Bản về trước thắng; bản kia bị huỷ và không được nhập (D33).
    - Giới hạn theo quota (L8): không nhân bản "phòng hờ".
- Bằng chứng: `gpu_dispatch._replicate_stragglers`; DECISIONS D33, D38b; HANDOFF_V9 §0.3.4.
- Áp dụng cho Quantization-AI: **GAP (tuỳ chọn)**.
    - Chỉ bật khi hàng đợi TODO rỗng, tài khoản đích còn ≥ 2× `est_h` quota, và job đã chạy > 2× `est_h`.
    - Thắng hay thua xác định theo `DONE`; bản thua bị huỷ qua SDK.
    - Cần L21 (cancel) và L88 (thư mục theo attempt) trước.

**L36. Phụ thuộc giữa job (`after`) và tự nối chặng**
- Quy tắc: chặng 2 được dispatch bằng script ngay khi output chặng 1 về, không chờ người poll.
- Bằng chứng: `research/sched/orchestrate.py` (bước 0, `after`); DECISIONS D38c.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`after` trong `main()`).

**L37. Danh sách tài khoản và cấu hình đóng băng vào state ở lần chạy đầu**
- Quy tắc: sửa plan sau đó không có tác dụng; muốn đổi thì sửa STATE.
- Bằng chứng: ISSUES A76 (W17 chỉ đẩy 5/20 phiên).
- Áp dụng cho Quantization-AI: **MỘT PHẦN, có bẫy tương tự**.
    - `main()` chỉ thêm id MỚI từ plan; job cũ trong `state.json` giữ `cfg` cũ dù plan đã sửa.
    - Thêm khi khởi động: so `cfg` của plan với state cho các job `TODO`. Khác thì `ev("PLAN_DRIFT <id>")` và cập nhật (chỉ khi job chưa đẩy). Job đã đẩy chỉ cảnh báo.

**L38. Từ chối khởi động khi thiếu môi trường, và kiểm một kernel chạy thật trong 5 phút**
- Bằng chứng: ISSUES A74; DECISIONS D38d; `research/sched/orchestrate.py:32` (`SystemExit` khi thiếu `SP`).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - `QLAB_ACCOUNTS` thiếu sẽ gây `KeyError`; `build_jobs` kiểm `RELEASE_OK`.
    - Thêm vào `main()`: sau lần push đầu tiên, nếu 5 phút sau không job nào có `seen_output` hoặc status RUNNING/QUEUED được xác nhận, ghi `ev("CANARY_FAIL")` và dừng push mới.

**L39. Hai orchestrator cùng chạy một đợt thì tranh nhau**
- Bằng chứng: ISSUES A97 (phải giết một tiến trình và nhận lại các phiên của nó).
- Áp dụng cho Quantization-AI: **GAP**.
    - Đầu `main()`: `fcntl.flock(open(WORK+'/orchestrator.lock','w'), LOCK_EX|LOCK_NB)`.
    - Thất bại thì `SystemExit("another orchestrator is running")`.

**L40. Chờ bằng watcher có timeout dài; hẹn giờ kiểm tra lại sau khi giới hạn sử dụng reset**
- Bằng chứng: ISSUES A79 (giới hạn 5 h dừng cả 7 agent; 2–4 h không dispatch); PDF2 §4 bước 5; `ke_hoach/VONG_TU_DONG_01_12.md`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (B9, B11). Thêm vào checklist:
    - Trước khi dừng phiên, hẹn một check-in bằng `send_later` hoặc tác vụ lịch sau thời điểm reset.
    - Lệnh resume chuẩn ghi trong README.

**L41. Đầy đĩa làm orchestrator chết và output bị cắt cụt âm thầm**
- Bằng chứng: ISSUES A80 (100% đĩa; output bị cắt; một file nguồn bị cắt); ISSUES A97 (46 GB staging; 10/13 orchestrator chết; 132 output bị cắt).
- Áp dụng cho Quantization-AI: **GAP**.
    - Trong `main()` mỗi vòng: `shutil.disk_usage(RESULTS).free < 5 GB` → `ev("DISK_LOW")`, ngừng `download()` (job giữ trạng thái chờ tải).
    - `< 2 GB` → ngừng push.
    - `download()` ghi vào `d + ".part"` rồi `os.replace` (như `gpu_dispatch._download`).
    - Xoá thư mục `WORK/k_*` (kernel đã đẩy) sau khi push thành công.

**L42. Ghi đồng thời vào một jsonl chung có thể làm mất dòng**
- Bằng chứng: ISSUES A91c (dòng w9f1 biến mất khỏi `runs.jsonl`).
- Áp dụng cho Quantization-AI: **GAP nhỏ**. Mọi chỗ append jsonl chung từ nhiều tiến trình/thread (`events.log` đã có `lock`; ledger mới; `results/*.jsonl` tổng hợp của `analyze.py`) dùng `fcntl.flock`.

**L43. Mô hình chi phí học từ số đo cùng cấu hình song song; hiệu chỉnh khi lệch**
- Quy tắc:
    - Ưu tiên `observed.jsonl`, sau đó registry, sau đó prior.
    - Không trộn wall time của run song song vào ước lượng nối tiếp.
    - Lệch × 2 thì điều tra ngay.
- Bằng chứng:
    - ISSUES A57: dự báo thấp ~2×; dự báo W3 157 phút, thực tế 153.
    - ISSUES A98: dự báo 150 phút, thực tế 560–720.
    - `research/sched/costs.py`.
- Áp dụng cho Quantization-AI: **GAP**.
    - `est_h` trong `make_plan.py` đang viết tay; A20: κ-cal mất 4.8 h ngoài dự kiến.
    - Thêm `qlab/observed.jsonl`: khi DONE, ghi (job_type, model, n_variants, accel, gpu_count, run_s, per-variant s) lấy từ `summary.json`.
    - `make_plan.py` lấy trung vị theo (job_type, model, accel); thiếu số đo thì dùng prior × 1.5.

**L44. Lập kế hoạch theo LPT**
- Quy tắc:
    - Job dài đẩy trước.
    - Job nặng chạy một mình.
    - Dùng ít tài khoản nhất trong phạm vi 5% makespan tốt nhất (D16).
    - Job vượt giới hạn phiên thì báo `Infeasible` thay vì crash.
- Bằng chứng: `research/sched/plan.py`; ISSUES A81; `research/reports/CHIEN_LUOC_CHIA_VIEC.md`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - TODO đang sắp theo `prio`. Đổi khoá sắp xếp thành `(prio, -est_h)`.
    - `make_plan.py` báo lỗi nếu `est_h > 11` cho một job trên T4 (L10).

**L45. Thử lại một lần trên TÀI KHOẢN KHÁC (danh sách `avoid`), sau đó FAILED**
- Bằng chứng: `research/sched/orchestrate.py` (`avoid`, `attempts >= 2`); `gpu_dispatch._push` (sắp ứng viên theo `avoid` và `used_by_job`).
- Áp dụng cho Quantization-AI: **GAP**.
    - `pick_account` không tránh tài khoản vừa lỗi.
    - Thêm `j.setdefault("avoid", []).append(owner)` khi lỗi hạ tầng; `pick_account` sắp ứng viên theo `(acc in avoid, acc in used_by_job, priority)`.

**L46. Sức khoẻ GPU theo tài khoản**
- Quy tắc: tài khoản nào luôn ra NO_GPU thì rút khỏi vòng quay GPU.
- Bằng chứng: ISSUES A91a, A94a, A96 (`T4_ONLY`).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`T4_ONLY`, `nogpu_strikes.json`, 2 strike thì cấm).

**L47. Trạng thái "unknown" không bao giờ dẫn tới hành động phá huỷ**
- Bằng chứng: ISSUES A70; `gpu_dispatch._poll` (`if st == "unknown": return`).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B10).

### 3. Multi-GPU L4×4

**L48. Mỗi GPU một tiến trình độc lập, không dùng DDP**
- Quy tắc:
    - Dùng `subprocess.Popen` với `CUDA_VISIBLE_DEVICES`.
    - Không dùng `multiprocessing` fork trong notebook.
- Bằng chứng: PDF2 §2 (GPU); `kaggle/l4x4/launcher.py`; `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`jobs.main()` gọi `Popen` với `CUDA_VISIBLE_DEVICES=i%ngpu`).

**L49. Hàng đợi động thay cho chia tĩnh**
- Quy tắc:
    - Hàng đợi là thư mục file. Worker nhận việc bằng `os.rename` nguyên tử (`todo/` → `claimed/<w>/`).
    - Việc được xếp theo LPT; worker ưu tiên việc dùng model nó đã nạp (`prefer`).
- Bằng chứng: `kaggle/l4x4/launcher.py`, `worker.py`, `common.py`.
- Áp dụng cho Quantization-AI: **GAP**.
    - `CFG[key][i::nw]` chia tĩnh: biến thể dài lệch nhau (κ-cal 4.8 h so với RTN vài phút) làm GPU ngồi chờ.
    - Thêm vào `jobs.main()`:
        - Parent ghi mỗi biến thể thành `OUT/queue/todo/<rank>_<name>.json`, rank theo `est_s` giảm dần.
        - Worker lặp: lấy file đầu tiên, `os.rename` sang `claimed/w{i}/`. Thành công thì chạy, `FileNotFoundError` thì lấy file kế.

**L50. Phần chung làm MỘT lần ở tiến trình cha; worker chỉ làm phần riêng**
- Quy tắc:
    - Stage S0–S6: probe, pre-read trọng số (16 luồng), copy hub cache một lần, rồi spawn worker.
- Bằng chứng: `kaggle/l4x4/launcher.py` (S1 pre-read); `kaggle/g1_boreas/launcher_src.py:33`; HUONG_DAN_L4x4.
- Áp dụng cho Quantization-AI: **GAP (ưu tiên cao)**.
    - B7: mỗi worker lặp lại pass 1 / Fisher / κ (wq) hoặc eval bf16 + sinh trace (forq), phí 20–40% GPU-giờ.
    - Cách sửa: tách `phase_shared(CFG)` chạy trong worker 0. Kết quả (Fisher, Hessian/act stats, trace) ghi vào `OUT/shared/*.pt` kèm `sha256`, rồi tạo `OUT/shared/READY`.
    - Worker khác poll `READY` (timeout = est), sau đó nạp lên GPU của mình.
    - Phương án khác: biến phase chung thành job riêng trong plan, job biến thể khai `after` và mount output qua `kernel_sources`.

**L51. Worker có heartbeat và được respawn; việc hỏng được thả lại hàng đợi**
- Quy tắc:
    - Worker chết thì respawn tối đa 2 lần.
    - Heartbeat im lặng 900 s thì kill.
    - Việc hỏng được thả lại hàng đợi tối đa 2 lần.
    - Riêng OOM được 6 lần thử: mỗi lần xoá cache và giảm cap một nửa.
- Bằng chứng: `kaggle/l4x4/launcher.py`, `worker.py`; ISSUES A61 (OOM bị coi như unit hỏng làm cháy 291 unit trong 30 s).
- Áp dụng cho Quantization-AI: **GAP**.
    - Hiện một worker lỗi làm cả job thành `worker failure`, rồi đẩy lại toàn bộ.
    - Thêm vào `jobs.main()`:
        - Vòng giám sát `p.poll()` kèm file `OUT/w{i}/hb` (mtime).
        - Worker rc ≠ 0: các biến thể đã `claimed` mà chưa có dòng `results.jsonl` được trả về `todo/` và worker được respawn, tối đa 2 lần.
        - rc −9: respawn với `QLAB_LOWMEM=1` (giảm batch hoặc ctx).

**L52. Kết quả ghi theo từng đơn vị; chạy bù chỉ làm phần thiếu**
- Quy tắc: lần chạy bù dùng chunk mới, không đo lại phần đã có.
- Bằng chứng: PDF2 §3.5 (W4b 22 phút, 0 OOM, `make_pairs3.py` bỏ các cặp đã đo).
- Áp dụng cho Quantization-AI: **GAP**. Xem L54.

**L53. Dò batch và xử lý OOM khi chạy**
- Quy tắc:
    - Dò batch: chọn batch nhỏ nhất đạt 97% throughput đỉnh, trong giới hạn `0.9 · VRAM / WPG`.
    - Gặp OOM khi chạy: chia đôi batch và chạy lại, sau đó giảm batch cho các unit sau.
- Bằng chứng: `kaggle/l4x4/task_extract.py` dòng 249–395.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Đã có batch sinh văn bản theo KV.
    - Cho eval PPL và Fisher (A10/A11): bọc forward bằng `try/except torch.cuda.OutOfMemoryError`, chia đôi batch hoặc đoạn rồi `torch.cuda.empty_cache()`.
    - Ghi `oom_splits` vào `PROV`.

**L54. Resume theo từng mục khi đẩy lại**
- Quy tắc: kết quả theo đơn vị ghi tăng dần; lần chạy lại bỏ qua đơn vị đã xong.
- Bằng chứng: `make_pairs3.py` (PDF2 §3.5); `kaggle/l4x4/worker.py` (unit đã có output thì bỏ qua); ISSUES A98.
- Áp dụng cho Quantization-AI: **GAP**.
    - Đẩy lại sau A20 làm lại từ đầu.
    - Khi orchestrator đẩy lại job đã có `results/<id>/**/results.jsonl` một phần:
        - Thêm `CFG["skip_done"] = [tên biến thể đã có dòng hợp lệ]`, rồi `jobs.py` lọc `CFG[key]`.
        - Hoặc khi push lại, thêm `kernel_sources=[ref attempt trước]` (kernel public) để đọc kết quả cũ.

**L55. Bậc thang precision có cổng kiểm**
- Quy tắc:
    - Thứ tự bf16 → tf32 → fp32.
    - Cổng: cosine ≥ 0.999 và kết quả láng giềng gần nhất không đổi.
    - TF32 phải bật có chủ đích. PyTorch mặc định bật TF32 cho conv trên Ampere/Ada.
- Bằng chứng: ISSUES A35; `kaggle/l4x4/task_extract.py`; PDF2 §2 (GPU).
- Áp dụng cho Quantization-AI: **GAP**.
    - RTX PRO 6000 và L4 hỗ trợ TF32, T4 thì không. PPL fp32 có thể lệch giữa các tầng (L23).
    - Đặt rõ `torch.backends.cuda.matmul.allow_tf32=False` và `torch.backends.cudnn.allow_tf32=False` trong `qlab.py` (hoặc theo `CFG`), ghi giá trị vào `PROV`.

**L56. Kích cỡ đơn vị việc**
- Quy tắc:
    - 30 s ≤ thời gian một unit ≤ 0.05 × thời gian tính.
    - Số unit ≥ 10 × số worker.
    - Số worker mỗi GPU: WPG ≤ vCPU // (3 × số GPU).
- Bằng chứng: `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`; `kaggle/l4x4/common.py`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Đơn vị của qlab là biến thể, mỗi cái hàng giờ, và chỉ có 2–6 biến thể mỗi job, nên cân bằng tải kém.
    - Với L4×4 (4 GPU): ưu tiên job ≥ 8 biến thể, hoặc gộp nhiều model nhỏ vào một job.
    - `big_gpu_workers` cho RTX đã có.

**L57. Đo hiệu suất trong kernel**
- Quy tắc:
    - `nvidia-smi` lấy mẫu mỗi 30 s, ghi `gpu_util.csv`.
    - Ghi `unit_walls.csv`.
    - Manifest có sha256.
- Bằng chứng: `kaggle/l4x4/launcher.py`, `monitor.py`.
- Áp dụng cho Quantization-AI: **GAP**.
    - A12 (nghẽn vì số lần khởi chạy kernel) chỉ phát hiện được qua thời gian chạy.
    - Thêm thread trong `jobs.main()` (tiến trình cha): `nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader` mỗi 30 s, ghi vào `OUT/gpu_util.csv`.
    - Ghi kèm `MemAvailable` của host (đọc `/proc/meminfo`), phục vụ A20 (nghi hết RAM host).

**L58. Giới hạn bộ nhớ phải đo trên trường hợp xấu nhất**
- Quy tắc: đo trên dataset hoặc model lớn nhất, không đo trên smoke nhỏ.
- Bằng chứng: ISSUES A61a (Oxford đầy VRAM sau 19 phút); PDF2 §6.6.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (checklist "Ước tính bộ nhớ cho T4 16 GB"; A2/A10/A11). Thêm: smoke cuối cùng chạy với model lớn nhất của đợt ở ctx đầy đủ, 1 batch.

**L59. GPU thường không nằm trên đường găng; đừng dàn GPU ra nhiều phiên**
- Bằng chứng: PDF2 §3.5 (một phiên L4×4 đủ cho 426 nghìn cặp trong 55 phút).
- Áp dụng cho Quantization-AI: **N/A phần lớn**. Đường găng của qlab chính là GPU. Phần đáng giữ: gom việc nhỏ vào một phiên thay vì nhiều phiên lẻ (mỗi phiên tốn thời gian chờ hàng đợi và mount).

**L60. RAM host: đo peak RSS từng job; hai job nặng trong một phiên dễ bị OOM-kill**
- Bằng chứng: `kaggle/cpu/build_cpu.py` (peak RSS cây tiến trình, `oom_suspect` khi rc −9/137); `research/sched/costs.py:38` (R15).
- Áp dụng cho Quantization-AI: **GAP**.
    - A20: hai worker bị SIGKILL cùng lúc, "chưa có số đo".
    - Thêm vào `jobs.main()`: theo dõi `VmHWM` của từng worker (`/proc/<pid>/status`) mỗi 30 s, ghi vào `summary.json` `worker_peak_rss_gb`.
    - Trước khi spawn: `nw × ước_tính_RAM_worker ≤ 0.8 × MemTotal`, nếu không thì giảm `nw`.

### 4. Song song CPU

**L61. Song song bằng tiến trình, không bằng luồng BLAS**
- Quy tắc: `OMP_NUM_THREADS = vCPU // (lanes × ipar)`; ipar giới hạn ở vCPU.
- Bằng chứng: `kaggle/cpu/build_cpu.py`; PDF2 §2 (CPU); ISSUES A92 (runner giới hạn ipar ≤ vCPU).
- Áp dụng cho Quantization-AI: **GAP**.
    - CNRG gọi `torch.set_num_threads(os.cpu_count())` trong MỖI worker, trong khi có 2 worker trên 4 vCPU, nên bị oversubscription.
    - Đổi thành `max(1, os.cpu_count() // int(os.environ.get("QLAB_NWORKERS", "1")))`.
    - Đặt `OMP_NUM_THREADS` và `MKL_NUM_THREADS` trong `env` khi `Popen`.

**L62. Worker fork bị OOM-kill làm `multiprocessing.Pool` treo mãi**
- Quy tắc:
    - Dùng `ProcessPoolExecutor` và bắt `BrokenProcessPool`.
    - Đặt `oom_score_adj=1000` cho worker để kernel giết worker chứ không giết tiến trình cha.
    - Chạy lại phần còn lại với một nửa số worker, cuối cùng chạy tuần tự.
    - Kết quả giống hệt từng bit.
- Bằng chứng: ISSUES A92 (13 phiên treo > 9 h); `hmmloc/exp/par.py`; `tests/test_par.py`; HANDOFF_V9 §0.3.1.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - qlab dùng `Popen` và `p.wait()` nên không treo; worker bị kill trả rc −9.
    - Còn thiếu: tiến trình cha có thể bị OOM-kill thay worker, mất `summary` và log. Trong worker, ghi `1000` vào `/proc/self/oom_score_adj` ngay đầu `main()` khi `QLAB_WORKER` được đặt.
    - Nếu sau này dùng `multiprocessing` cho grid (κ, allocator), sao `par.py`.

**L63. Heartbeat 10 phút trong job dài để thấy được job treo**
- Bằng chứng: ISSUES A92 (không có output cho tới khi job kết thúc); `kaggle/cpu/build_cpu.py` (heartbeat 600 s).
- Áp dụng cho Quantization-AI: **GAP**.
    - Thread trong `qlab.py` in `[hb] <utc> stage=<PROV['stage']> elapsed=<s> rss=<GB>` mỗi 600 s.
    - Orchestrator: nếu RUNNING > 2× `est_h` mà log trực tiếp không có heartbeat mới trong 30 phút, ghi `ev("HANG_SUSPECT")`.

**L64. Song song trong job phải cho kết quả giống hệt từng bit**
- Quy tắc: giữ thứ tự, chọn phần tử nhỏ nhất đầu tiên theo thứ tự lưới; có test.
- Bằng chứng: `hmmloc/exp/par.py` (`pmap`, `argmin_first`); `tests/test_par.py`; PDF2 §3.6.
- Áp dụng cho Quantization-AI: **N/A hiện tại**. Nếu song song hoá grid κ hoặc allocator thì áp dụng ngay.

**L65. Mô hình chi phí của song song**
- Quy tắc:
    - Thời gian: `t(ipar) = t1 · ((1−f) + f/ipar)`.
    - Bộ nhớ: `m1 · (1 + 0.5(ipar−1))`.
    - Job ≥ 20 phút chạy một mình; lanes × ipar = 4 vCPU; RAM ≤ 26 GB; phiên ≤ 11 h.
- Bằng chứng: `research/sched/costs.py`, `plan.py`; ISSUES A57.
- Áp dụng cho Quantization-AI: **N/A trực tiếp** (qlab gần như chỉ chạy GPU). Dùng khi đưa pha CPU (phân tích, κ trên CPU) lên kernel CPU.

**L66. VM L4×4 (48 vCPU, 189 GB RAM) dùng được cho việc CPU nặng; phiên CPU 4 vCPU cho việc nhẹ**
- Bằng chứng: DECISIONS D38a; `plan.py` (`plan_mixed`); `kaggle/cpu/build_cpu.py --l4`.
- Áp dụng cho Quantization-AI: **N/A hoặc tuỳ chọn**. Pha CPU-bound lớn (ví dụ phân tích trace) có thể chạy trên VM L4 thay vì máy cục bộ.

**L67. Container cục bộ không dùng để tính nặng**
- Quy tắc: dispatch lên Kaggle; cục bộ chỉ kiểm ≤ 2 ô, mỗi lần một smoke.
- Bằng chứng: ISSUES A73; DECISIONS D36; `AGENTS.md` §4.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B5).

### 5. Thực hành code và kiểm thử

**L68. Mọi script chạy trên Kaggle phải báo lỗi rõ, không im lặng**
- Quy tắc: tạo thư mục output; lỗi thì `exit 1`; không nuốt lỗi với rc 0.
- Bằng chứng: ISSUES A59 (8 ô hỏng âm thầm).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - `jobs.py:298` bắt mọi exception của một biến thể (`skip <name>`) rồi job vẫn `] DONE`.
    - Thêm: `finish()` in `QLAB_SKIPPED n=<k>`. Orchestrator coi `n>0` là `PARTIAL`: ghi ledger, không đánh DONE sạch, và báo trong `analyze.py`.

**L69. Định danh code nhúng lúc build, ghi vào mỗi dòng kết quả**
- Quy tắc: nhúng `build_commit` (git short + dirty) và `code_sha` (sha nội dung code đã gửi).
- Bằng chứng: ISSUES A36 (195 dòng `nogit`); `kaggle/cpu/build_cpu.py` (`code_identity()`); `research/merge_remote_runs.py` (điền `git_commit` từ manifest).
- Áp dụng cho Quantization-AI: **GAP**.
    - `release.py` có `RELEASE_OK sha256=` nhưng không nhúng vào kernel.
    - Trong `build_jobs.write_kernel`, thay `__RELEASE__` bằng nội dung `RELEASE_OK` và `git rev-parse --short HEAD` (+ `-dirty`), gán vào `PROV["release"]`.
    - `orchestrator_meta.json` cũng ghi giá trị này.

**L70. Gói code gửi đi phải chứa mọi module được import**
- Bằng chứng: ISSUES A74b (`ModuleNotFoundError: research.pilots`).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ**. Script một file; A13 đã thêm chạy thử script đã build.

**L71. Test orchestrator bằng Kaggle giả lập, có đồng hồ tiêm vào**
- Quy tắc: kịch bản gồm rate-limit, NO_GPU, gpu_limit, push lỗi, job chậm, crash rồi resume.
- Bằng chứng:
    - `research/sched/test_gpu_dispatch.py` (21 kịch bản), `test_sched.py`.
    - `FakeBackend` trong `research/sched/orchestrate.py` assert không vượt slot.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**.
    - Checklist yêu cầu chạy `main()` với giả lập (A15); `otest` có ở B10.
    - Biến thành test cố định trong `test_qlab.py`:
        - Lớp `FakeKG` thay `kg()`, có `clock()`.
        - Assert: không bao giờ xoá khi status không rõ; không vượt `MAX_GPU_PER_ACC`; lỗi code không thử lại; NO_GPU không tính là retry.
    - `release.py` chạy test này.

**L72. Mọi tối ưu phải có test chứng minh kết quả không đổi, viết trước khi chạy đợt**
- Bằng chứng: PDF2 §3.6 (`tests/_forward_ref.py`, `test_forward_bitwise.py` 2 304 cấu hình).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. Nên có test tham chiếu cho `token_nll` theo đoạn so với full log-softmax (A2), và GPTQ có cache so với không cache.

**L73. So sánh float giữa các máy dùng dung sai; tính một lần rồi cắt, thay vì tính lại theo khúc**
- Bằng chứng: ISSUES A68, A72.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ một phần** (self-check). Rà các assert `==` trên float trong self-check của `jobs.py`.

**L74. Chạy thử cục bộ không được ghi vào registry hoặc kết quả chung**
- Quy tắc: redirect `ROOT`/`REG` sang thư mục tạm (mẫu `run_redirect`).
- Bằng chứng: PDF2 §6, `handoff/archive_2026-12-02/PDF2_Engineering_Operations_Lessons.md`.
- Áp dụng cho Quantization-AI: **GAP nhỏ**. Smoke cục bộ phải đặt `QLAB_RESULTS=$(mktemp -d)`. Thêm assert trong `analyze.py`: bỏ dòng có `PROV["platform"] != "kaggle"`, trừ khi có `--include-local`.

**L75. Chạy canary 1–2 ô trước đợt lớn, kèm kiểm đáp án đã biết cho script chấm**
- Bằng chứng: ISSUES A88 (canary bắt 2 bug; scorer in "GO 0/0" trên tập rỗng).
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (smoke). Thêm vào `test_qlab.py` một known-answer cho `analyze.py`: dữ liệu giả có ΔPPL biết trước, và tập rỗng phải bị từ chối.

**L76. Quy tắc quyết định viết thành code trước khi có kết quả; không chấm trên tập dở dang**
- Bằng chứng: ISSUES A62, A63 (H37 "đạt" giả trên 148/153 ô); PDF2 §6.1–6.3.
- Áp dụng cho Quantization-AI: **GAP**. `analyze.py` thêm `--require-complete`: mọi id trong plan có trạng thái DONE trong `state.json`, nếu không thì thoát 2. Bảng kết luận chỉ sinh với cờ này.

**L77. Bộ lọc đường dẫn quá rộng làm nhiễm dữ liệu**
- Quy tắc: kiểm sanity định lượng so với bản tham chiếu.
- Bằng chứng: ISSUES A95 (`/stereo_centre` khớp cả `segmentation_masks_small/...`; row cosine 0.04).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ một phần** (manifest sha256 của assets). Thêm: header kiểm `config.json` của model đã nạp (`_name_or_path`, `num_hidden_layers`) khớp manifest.

**L78. Đếm từ dữ liệu, không từ giả định**
- Bằng chứng: ISSUES A90 (giả định 2 fold, brisbane có 3).
- Áp dụng cho Quantization-AI: **Quy tắc chung**. Ví dụ: số layer hay số ma trận lấy từ model, không hardcode.

**L79. Ghim phiên bản; clone đầy đủ**
- Bằng chứng: ISSUES A40, A47.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`PIN` trong `build_jobs.py`). Xem L27 về clone nông.

**L80. Bảo mật token**
- Quy tắc:
    - Token chỉ ở `$SP/secrets/accounts.tsv` (chmod 600), đọc qua wrapper.
    - Không in, commit hay log token.
    - Quét `KGAT_` trước mỗi commit.
- Bằng chứng: `handoff/Process/OPERATING_GUIDE.md` §Token; `ke_hoach/KE_HOACH_V9.md:171`; HANDOFF_V10 dòng 530.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (`QLAB_ACCOUNTS` ngoài repo; checklist `grep -r KGAT`). Thêm pre-commit hook đơn giản hoặc bước trong `release.py`: `git grep -nE 'KGAT_[A-Za-z0-9]{6}'` phải rỗng.

**L81. Stage file theo đường dẫn tường minh, không `git add -A` khi agent khác đang sửa**
- Bằng chứng: ISSUES A77.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. Thêm vào checklist.

**L82. Payload gửi kèm kernel: gửi registry RỖNG; kernel chỉ ghi dòng của nó, merge cấp id mới**
- Bằng chứng: ISSUES A71, A53; `research/merge_remote_runs.py`.
- Áp dụng cho Quantization-AI: **N/A** (qlab không gửi registry).

**L83. Tài liệu: code trong docs trích tự động từ code thật; md2pdf cần dòng trống trước danh sách**
- Bằng chứng: `research/reports/l4x4_strategy/build_doc.py`; `automation/md2pdf_chrome.py`.
- Áp dụng cho Quantization-AI: **Tuỳ chọn**.

### 6. Giám sát, thu kết quả và gộp

**L84. Manifest theo job**
- Quy tắc:
    - Mỗi job ghi: rc, wall_min, peak_rss_gb, oom_suspect, mount_s, build_commit, code_sha.
    - Khi nhập, kiểm rc của TỪNG job.
- Bằng chứng: `kaggle/cpu/build_cpu.py` (`cpu_manifest.json`); ISSUES A93.
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (`summary.json`, `worker_rc`). Bổ sung theo L60, L68, L69: `per_variant: [{name, rc|skipped, wall_s, peak_vram_gb}]`.

**L85. Gộp kết quả idempotent**
- Quy tắc:
    - Marker `.merged`.
    - Khoá gộp là (remote id, timestamp, ô), không phải tên kernel.
- Bằng chứng: `research/merge_remote_runs.py`; `research/sched/waves/import_worktree.py`; ISSUES A53 (6 009 dòng gộp trùng).
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (mỗi job một thư mục). Xem L88.

**L86. Một đợt = một worktree hoặc bản phát hành ở commit đã khoá**
- Bằng chứng: PDF2 §4 bước 3.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B1: `release/` đóng băng + `RELEASE_OK`).

**L87. Kiểm sau khi gộp**
- Quy tắc: kiểm số dòng, ô trùng, `git_commit`; mọi job ok phải có dòng kết quả.
- Bằng chứng: PDF2 §4 bước 6; ISSUES A80, A89.
- Áp dụng cho Quantization-AI: **GAP**. `analyze.py --check`: mỗi job DONE có đủ dòng cho mọi biến thể; không có (job, biến thể) trùng; mọi dòng có `PROV.release` (L69).

**L88. Thư mục kết quả theo lần thử; bản về sau bản thắng thì không nhập**
- Bằng chứng: `gpu_dispatch._download` (tải vào `.part_<slug>`, rồi `os.replace`; marker `.gpu_dispatch.json`; bản về sau bản thắng thì xoá).
- Áp dụng cho Quantization-AI: **GAP**.
    - `download()` ghi đè `results/<id>/` cho mọi trạng thái, kể cả ERROR, nên lần lỗi rồi lần thành công trộn file.
    - Đổi thành `results/<id>/a<attempt_total>_<status>/`, và symlink hoặc file `CURRENT` trỏ tới lần DONE.

**L89. Watcher báo cả tần suất bất thường, không chỉ ERROR/COMPLETE**
- Bằng chứng: qlab B11; `kaggle/l4x4/monitor.py`.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B11). Bổ sung ngưỡng từ ledger (L34): tỉ lệ stuck theo tầng trong 1 h > 50% thì báo.

**L90. Sổ tài nguyên dựng tự động từ log**
- Quy tắc: theo kernel ghi account, start, wall, số GPU, GPU-giờ, task.
- Bằng chứng: `handoff/Process/build_ledger.py`, `RESOURCE_LEDGER.md`.
- Áp dụng cho Quantization-AI: **GAP rẻ**. Từ `gpu_ledger.jsonl` (L34), sinh `experiments/RESOURCE_LEDGER.md` (tổng GPU-giờ theo tài khoản, tầng và họ job) để quản lý quota (L8).

**L91. Dữ liệu chỉ có trong scratchpad sẽ mất khi đổi container**
- Quy tắc: khôi phục được từ output Kaggle, nhưng phải có công cụ dựng lại byte-identical.
- Bằng chứng: ISSUES A67, A93, A94b; `kaggle/v9_sota/v9s_recover.py`; HANDOFF_V9 §0.3.5.
- Áp dụng cho Quantization-AI: **GAP**.
    - `QLAB_WORK` mặc định `/tmp/qlab_work`: `state.json`, `events.log`, `nogpu.json`, `excluded.json` đều nằm ở đó.
    - Đổi mặc định sang thư mục bền: `experiments/qlab/work/` (gitignored), hoặc sao lưu `state.json` + ledger vào repo sau mỗi DONE.
    - Kết quả `results/` phải được commit sớm.

**L92. Không chạy đè báo cáo đã commit khi thiếu dữ liệu nguồn**
- Bằng chứng: HANDOFF_V9 §0.3.10.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. `analyze.py` không ghi đè file báo cáo nếu số dòng đầu vào ít hơn lần trước. Kiểm bằng cách so với dòng đếm cũ lưu trong header báo cáo.

**L93. Container restart giết mọi tiến trình cục bộ; scratchpad và secret có thể còn hoặc mất**
- Quy tắc: luôn có một lệnh resume duy nhất.
- Bằng chứng: ISSUES A79, A86, A93.
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (B13). Bổ sung L91.

### 7. Bàn giao và tài liệu

**L94. Có một điểm vào duy nhất cho việc đọc và chạy**
- Quy tắc:
    - `READ_ME_FIRST`, bàn giao hợp nhất thành MỘT file (D41).
    - `MANIFEST` có sha256.
    - `OPERATING_GUIDE` có bảng sự cố → hành động.
- Bằng chứng: `READ_ME_FIRST.md`; `handoff/HANDOFF_V10.md`; `handoff/Process/{OPERATING_GUIDE.md, MANIFEST.md, build_manifest.py}`; DECISIONS D41.
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (`LESSONS_LEARNED.md` + checklist). Thêm `experiments/OPERATING_GUIDE.md`:
    - Biến môi trường.
    - Lệnh chuẩn: release, orchestrate, resume, watcher.
    - Bảng sự cố → hành động: STUCK, NO_GPU, RATELIMIT, OOM, DISK, restart.

**L95. Cuối mỗi phiên làm việc cập nhật STATE/FINDINGS/DECISIONS/ISSUES, rồi commit và push**
- Bằng chứng: `AGENTS.md` §5.
- Áp dụng cho Quantization-AI: **MỘT PHẦN** (LESSONS_LEARNED đóng vai ISSUES). Thêm `experiments/STATE.md` ngắn: đợt nào đang chạy, lệnh resume, việc dở.

**L96. Mẫu ghi một sự cố**
- Quy tắc: mã, ngày giờ UTC, triệu chứng, nguyên nhân (của mình hay của nền tảng), hậu quả định lượng, cách sửa (commit), quy tắc phòng ngừa, trạng thái OPEN/FIXED.
- Bằng chứng: `research/ISSUES.md` (A29–A99).
- Áp dụng cho Quantization-AI: **ĐÃ CÓ** (bảng A/B trong LESSONS_LEARNED). Thêm cột trạng thái và commit sửa.

**L97. Mỗi bài học phải đi kèm một cơ chế tự động**
- Quy tắc: biện pháp là test, assert hoặc kiểm trong orchestrator, không chỉ là chữ.
- Bằng chứng: `research/reports/ENGINEERING_LESSONS.md` (R1–R21).
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. Nhiều mục B chỉ là quy tắc chữ (B4, B6, B11). Các GAP ở Phần 3 biến chúng thành code.

**L98. Có mẫu prompt bàn giao cho phiên mới**
- Quy tắc: thứ tự đọc; token người dùng cấp riêng.
- Bằng chứng: `research/handoff_v4/00_HUONG_DAN_DOC.md`; `handoff/ENVIRONMENT_UPDATE_2026-11-29.md`.
- Áp dụng cho Quantization-AI: **GAP rẻ**. Thêm mục "Prompt khởi động phiên mới" vào `OPERATING_GUIDE` (L94).

**L99. Có mục tự đánh giá "những gì nên làm khác đi"**
- Bằng chứng: PDF2 §6.
- Áp dụng cho Quantization-AI: **Tuỳ chọn**. Thêm mục C2 vào LESSONS_LEARNED.

### 8. Chia việc cho agent

**L100. Agent phụ cũng phải tuân PROTOCOL**
- Quy tắc: không nhìn tập test; chỉ đưa cho agent phụ dữ liệu được phép xem.
- Bằng chứng: ISSUES A69.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. Brief agent phụ nêu rõ: không đọc PPL test hay tập đánh giá cuối khi chọn cấu hình; chỉ dùng tập calib/dev.

**L101. Agent phụ dispatch lên Kaggle, không chạy trên container cục bộ**
- Quy tắc: cục bộ chỉ kiểm ≤ 2 ô; mỗi brief cung cấp danh sách dòng job theo từng ô.
- Bằng chứng: ISSUES A73; DECISIONS D36.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. Ghi vào brief mẫu.

**L102. Không âm thầm chọn đường chậm hơn để khỏi phải hỏi (D37)**
- Quy tắc: nếu một thao tác nhanh trong quyền được cấp giúp đợt nhanh hơn (public dataset, thêm tài khoản) thì làm, hoặc hỏi ngay.
- Bằng chứng: `AGENTS.md` §4 (D37/A75).
- Áp dụng cho Quantization-AI: **Quy tắc chung**.

**L103. Tối đa khoảng 4 orchestrator hoặc agent cùng gọi API**
- Bằng chứng: PDF2 §6.7; ISSUES A90.
- Áp dụng cho Quantization-AI: **GAP**. Kết hợp với L32 (gate) và L39 (lock).

**L104. Giới hạn sử dụng dừng mọi agent cùng lúc**
- Quy tắc: state trên đĩa; hẹn check-in sau khi reset; vòng tự động có quy tắc dừng.
- Bằng chứng: ISSUES A79; `ke_hoach/VONG_TU_DONG_01_12.md`.
- Áp dụng cho Quantization-AI: **MỘT PHẦN**. Xem L40.

**L105. Khi agent khác đang sửa code chung: stage tường minh và chỉ build từ commit đã rà diff**
- Bằng chứng: ISSUES A77.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. `release.py` từ chối khi `git status --porcelain experiments/qlab` có file của người khác chưa commit. Tối thiểu là in cảnh báo.

**L106. Tái dùng hạ tầng đã kiểm, không viết lại cho mỗi pilot**
- Bằng chứng: DECISIONS D38e.
- Áp dụng cho Quantization-AI: **Quy tắc chung**. Mọi biến thể mới đi qua `jobs.py` và `release.py`, không viết kernel tay.

**L107. Mỗi giả thuyết có quy tắc quyết định viết sẵn trước khi đọc pilot**
- Bằng chứng: PDF2 §6.8; `ke_hoach/VONG_TU_DONG_01_12.md` §4.
- Áp dụng cho Quantization-AI: **GAP (quy trình)**. Xem L76.

**L108. Phân vai một điều phối viên với nhiều track; mỗi track có state và wave tag riêng**
- Quy tắc: slot GPU dùng chung qua sổ slot.
- Bằng chứng: ISSUES A90, A91b; HANDOFF_V10 §0.6.
- Áp dụng cho Quantization-AI: **GAP** khi chạy song song nhiều track. Cần L31 và L32.

---

## PHẦN 3. GAPS ƯU TIÊN (xếp theo tác động)

1. **Phân loại lỗi code/hạ tầng; không đẩy lại y nguyên sau lỗi code hoặc OOM** (L29, L14, L30)
    - Tác động: A20 cho thấy đẩy lại cùng cấu hình chắc chắn lặp lỗi và tốn thêm 7 h GPU.
    - Sửa trong `orchestrate.py`: `classify()` → CODE / OOM_SUSPECT / INFRA, ghi `ERROR.log`, đặt `retry_on_error` mặc định là False với CODE.
2. **Không đi quá giới hạn 12 h; resume theo biến thể** (L10, L54, L52)
    - Tác động: job dài mất toàn bộ phần chưa ghi.
    - Sửa:
        - `jobs.py`: ngân sách thời gian, không bắt đầu biến thể mới sau 11.3 h.
        - Orchestrator: truyền `skip_done` khi đẩy lại.
3. **Phần chung chạy một lần, hàng đợi động giữa các GPU** (L50, L49, L51)
    - Tác động: B7 phí 20–40% GPU-giờ; chia tĩnh làm GPU ngồi chờ; một worker lỗi làm hỏng cả job.
    - Sửa trong `jobs.main()`: `phase_shared` + `READY`, hàng đợi file `os.rename`, respawn ≤ 2.
4. **Slot GPU: mặc định 2 mỗi tài khoản và xử lý `gpu_limit`** (L7, L31)
    - Tác động: hiện chỉ dùng một nửa năng lực song song (B4).
    - Sửa: `MAX_GPU_PER_ACC=2` trong code; nhánh `gpu_limit` không tính là lần thử.
5. **Ngân sách API: gate chéo tiến trình và poll thích ứng** (L32, L33, L103)
    - Tác động: B10 từng mất 2.7 h.
    - Sửa: `ThreadPoolExecutor(12)` có thể nổ ngân sách; dùng `_gate` 1.5 s / 90 s và `next_check` thích ứng.
6. **Thu kết quả an toàn** (L15, L41, L88, L91)
    - Tác động: output bị cắt âm thầm; đầy đĩa; trộn lần lỗi với lần thành công; state nằm trong `/tmp`.
    - Sửa: `verify_download` + `--file-pattern`, kiểm `disk_usage`, thư mục theo attempt, `QLAB_WORK` bền.
7. **Ledger mỗi lần thử, sổ tài nguyên và mô hình chi phí học từ số đo** (L34, L90, L43, L8)
    - Tác động: quản lý quota 30 h/tuần, đo tỉ lệ stuck theo tầng (B6), `est_h` đúng hơn (A20).
8. **Huỷ bằng SDK và đọc log trực tiếp** (L21, L22)
    - Tác động: không mất log và output khi bỏ một lần thử; NO_GPU và GPU_OK thấy trong vài giây thay vì chờ kết thúc.
9. **Định danh code trong mỗi dòng kết quả** (L69) và **phần cứng/precision trong `PROV`** (L23, L55)
    - Tác động: truy vết, không trộn bảng giữa T4 và RTX; TF32 tắt rõ ràng.
10. **Guard kiểm số GPU, file marker, và `kernels pull -m` sau lần push đầu** (L6, L3, L2)
    - Tác động: chặn lỗi kiểu A96 (29/29 kernel nhầm tầng) và phiên thiếu GPU.
11. **Khoá một orchestrator duy nhất và canary 5 phút** (L39, L38)
12. **Heartbeat, peak RSS, `gpu_util.csv`, `oom_score_adj` cho worker** (L63, L60, L57, L62)
    - Tác động: chẩn đoán A20 (SIGKILL) và A12 (nghẽn khởi chạy kernel) bằng số đo thay vì đoán.
13. **Luồng CPU không bị oversubscription trong CNRG** (L61)
14. **Analyze: không chấm trên tập dở dang, có known-answer test, `--check` sau khi gộp** (L76, L75, L87, L92)
15. **Cờ `no_t4` / `min_vcpu`; cảnh báo `PLAN_DRIFT`; nhân bản straggler có giới hạn quota** (L26, L37, L35)
16. **Tài liệu: `OPERATING_GUIDE` + `STATE` + prompt bàn giao; assert script < 900 KB; test grant theo tầng** (L94, L95, L98, L9, L2)

---

## PHẦN 4. FILE NÊN COPY NGUYÊN VĂN (chưa có trong `experiments/hmm_ref/`)

Nguồn: `origin/hmm-core-localization@40911ff`. Gợi ý đích: `experiments/hmm_ref/<cùng đường dẫn tương đối>`.

**Kiểm tra secret:**
- Đã quét `KGAT|api_key|token` trên mọi file dưới đây, và `git grep KGAT_[A-Za-z0-9]{6,}` trên toàn nhánh: **không file nào chứa token**.
- Các chỗ khớp chữ "token" đều là mô tả, không phải giá trị:
    - `OPERATING_GUIDE.md` mô tả định dạng `accounts.tsv`.
    - `task_extract.py` dùng "return_token" và "clstoken" của DINOv2.
    - `build_ledger.py` ghi "Tokens are never read".
- **Lưu ý riêng tư:** nhiều file chứa TÊN TÀI KHOẢN Kaggle của lab và tên dataset theo chủ sở hữu. Không phải secret, nhưng không đưa ra dịch vụ bên ngoài; giữ trong repo riêng tư.
    - Cụ thể: `dispatch_e18_wave.py`, `RESOURCE_LEDGER.md`, `gpu_ledger.jsonl` (đã có), `ISSUES.md`, `AGENTS.md`, `HANDOFF_V9.md`, `kaggle/gpu_probe/kernel-metadata.json`.

| File | Lý do (một dòng) |
|---|---|
| `kaggle/l4x4/common.py` | Hàm chung: hàng đợi file, LPT rank, heartbeat, cỡ unit, WPG; nền cho L49/L51/L56 |
| `kaggle/l4x4/launcher.py` | Mẫu S0–S6: probe, pre-read trọng số, respawn ≤ 2, kill khi heartbeat im 900 s, `gpu_util.csv`, manifest sha256 (L50/L51/L57) |
| `kaggle/l4x4/worker.py` | Worker nhận việc bằng `os.rename`, thả lại unit hỏng, OOM 6 lần thử, xoá cache và giảm cap (L49/L51, A61) |
| `kaggle/l4x4/monitor.py` | Watcher cho phiên L4×4 qua wrapper (không in token) (L89) |
| `kaggle/l4x4/build.py` | Builder gửi payload lớn qua dataset để script ~20 KB (L9, A31); xem cả bẫy A96 ở đây |
| `kaggle/l4x4/task_extract.py` | Dò batch 97% đỉnh, chia đôi batch khi OOM, bậc thang precision có cổng cosine (L53/L55); có code đặc thù VPR, chỉ dùng làm mẫu |
| `kaggle/l4x4/test_runner_local.py`, `kaggle/l4x4/test_extract_local.py` | Test cục bộ cho runner đa GPU, không cần GPU (L71) |
| `kaggle/cpu/build_cpu.py` | Runner CPU: tar+b64, `code_identity()`, peak RSS cây tiến trình, `oom_suspect`, heartbeat 600 s, `OMP = vCPU // (lanes×ipar)`, `cpu_manifest.json` (L60/L61/L63/L69/L84) |
| `kaggle/gpu_probe/kernel-metadata.json`, `kaggle/gpu_probe/probe.py` | Probe phần cứng tối thiểu (checksum matmul fp64) để kiểm một tầng hoặc tài khoản trước đợt (L3) |
| `hmmloc/exp/par.py` + `tests/test_par.py` | Pool chịu được OOM: `BrokenProcessPool`, `oom_score_adj` 1000, giảm một nửa worker, kết quả giống hệt từng bit (L62/L64, A92) |
| `research/merge_remote_runs.py` | Gộp idempotent, điền `git_commit` từ manifest build (L69/L85) |
| `research/sched/waves/consolidate.sh`, `import_worktree.py`, `import_local.py` | Quy trình gộp đợt theo khoá (remote id, timestamp, ô), chống gộp trùng A53 (L85/L87) |
| `handoff/Process/OPERATING_GUIDE.md` | Runbook mẫu: biến môi trường, lệnh chuẩn, bảng sự cố → hành động (L94). Chỉ mô tả định dạng file token, không có giá trị |
| `handoff/Process/build_ledger.py`, `handoff/Process/build_manifest.py` | Dựng RESOURCE_LEDGER từ log và MANIFEST sha256 (L90/L94); không đọc token |
| `kaggle/g4_nclt/build_collect.py` | Kernel "collector" để tránh HTTP 429 và cắt cụt khi output có hàng nghìn file (L15, A85c) |
| `kaggle/v9_sota/v9s_recover.py` | Mẫu dựng lại byte-identical đầu vào bị mất cùng scratchpad từ kernel đã chạy (L91, A93) |
| `automation/gpu_watch.py` | Đọc log một phần của kernel đang chạy để thấy tên GPU sớm (L22) |
| `automation/md2pdf_chrome.py` | md → PDF Unicode cho tài liệu bàn giao tiếng Việt (L83) |
| `research/ISSUES.md` (chỉ các mục ops A29–A99) | Nguồn gốc của mọi bài học trên, có số đo; dùng để tra cứu |
| `research/DECISIONS.md` (D13–D49, nhất là D16, D28, D33, D36–D38, D41) | Các quyết định vận hành của người dùng (parsimony, nhân bản, dispatch Kaggle, không đi đường chậm) |
| `handoff/archive_2026-12-02/PDF2_Engineering_Operations_Lessons.md` | Bản PDF2 mới nhất (v6): bảng lỗi → quy tắc, quy trình một đợt v6, tự đánh giá §6. Có 2 chữ "token" ở dạng mô tả |
| `handoff/archive_2026-12-06/HANDOFF_V9.md` §0.3 | 10 bài học vận hành bắt buộc (A92, A93, quota, restart, bộ kiểm an toàn chặn cancel) |
| `AGENTS.md` | Luật cho agent: D36/D37/D38, A96; mẫu "luật bắt buộc" cho `experiments/AGENTS.md` |
| `research/handoff_v4/00_HUONG_DAN_DOC.md` | Mẫu prompt và thứ tự đọc cho phiên mới (L98) |
| `ke_hoach/VONG_TU_DONG_01_12.md` | Mẫu vòng tự động: quy tắc dừng, quy tắc quyết định viết sẵn, xử lý giới hạn 5 h (L104/L107) |

Không cần copy, vì đã có trong `hmm_ref` và giống hệt (đã `diff`):
- `ENGINEERING_LESSONS.md`, `CHIEN_LUOC_CHIA_VIEC.md`, `CHIEN_LUOC_TOI_UU_GPU_L4x4.md`, `HUONG_DAN_L4x4.md`, `07_HA_TANG_VA_QUY_TAC.md`.
- `sched/*.py`, `gpu_ledger.jsonl`, `gpu_guard.py`.
- `kag.sh`, `collect.sh`. Nguồn thật nằm ở `research/handoff_v4/tools/`.

Không nên copy:
- `research/sched/waves/jobs_*.txt` và `plan_*.json`: dữ liệu riêng của HMM.
- `research/dispatch_e18_wave.py`: LEGACY, có hardcode tên tài khoản.
- `research/run_queue.sh`: chỉ có `xargs -P` + `timeout 7200`. Ý tưởng đã ghi ở L67.
