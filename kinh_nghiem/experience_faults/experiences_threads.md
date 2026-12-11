# Lỗi đã mắc — Chia luồng / chia việc: điều phối, lập lịch, retry, watchdog, nhiều agent

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 18 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (8 mục)

### HMMREF-R14 — Monitor lặp lại sự kiện cũ; merge thủ công quên commit
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R14 · 28/11/2026
- **Chuyện gì xảy ra:** Monitor/poller báo lại sự kiện cũ; merge kết quả thủ công nhưng quên commit.
- **Quy tắc:** Đánh dấu `.merged` cho kết quả đã gộp; `collect.sh` tự merge + commit + push.

### HMMREF-R17 — Hàng đợi chờ bằng `pgrep -f <mẫu>` tự khớp chính nó
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R17 · 28/11/2026
- **Chuyện gì xảy ra:** `pgrep -f <mẫu>` khớp chính dòng lệnh của script chờ → chờ mãi, không job nào chạy.
- **Quy tắc:** Không chờ bằng pgrep theo mẫu có trong chính script; nối hàng đợi tuần tự trong một vòng lặp, hoặc chờ theo PID / file cờ.
- Xem thêm: VQ-4

### QL-A15 — Bug của chính bản sửa A14 làm crash bộ điều phối
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A15
- **Chuyện gì xảy ra:** Kiểm "quota đứng yên" đọc `j["pushed_at"]` của mọi job, kể cả job TODO chưa từng đẩy; bộ điều phối crash (`KeyError: 'pushed_at'`) 30 s sau restart. Phát hiện ngay nhờ đọc `events.log` sau restart. Sửa: tách hàm `quota_stall_check()` có test đủ loại trạng thái (TODO thiếu `pushed_at`, DONE, CPU, job cũ thiếu `quota_at_push`, quota cũ, job chạy chưa đủ lâu); smoke 2 vòng `main()` trên bản sao `state.json` thật với Kaggle giả lập.
- **Nguyên nhân:** Chỉ test hàm lẻ, không chạy vòng `main()` trên state thật.
- **Quy tắc:** Mọi sửa bộ điều phối phải chạy ít nhất 1 vòng `main()` trên bản sao state thật (mock Kaggle) trước khi restart; đọc `events.log` ngay sau restart.

### QL-A20 — Qwen3-4B trên T4: κ 4.8 h/worker, SIGKILL cả 2 worker, rồi orchestrator tự đẩy lại y nguyên
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A20
- **Chuyện gì xảy ra:** (1) κ-calibration 17 363 s (4.8 h) mỗi worker, cả 2 worker tự lặp lại; sau 7.0 h mới xong biến thể tier đầu thì cả 2 worker bị SIGKILL (rc −9) cùng lúc, 21 s sau khi chuyển biến thể (nghi hết RAM host: mỗi worker giữ snapshot trọng số ~7.2 GB + cache kích hoạt trên host; chưa có số đo xác nhận). `wq-q4b-w2g32` mất 7 h (giữ được rtn, gptq, tier_row_fisher). (2) Bộ điều phối tự đẩy lại đúng cấu hình đó lên T4. (3) Kernel có grant cuộc thi (RTX/L4) bị 400 Bad Request khi `enable_internet: true`; 7 lần đẩy RTX đầu bị 400.
- **Nguyên nhân:** Ước lượng thời gian không tính pha đắt nhất × số worker; orchestrator retry mọi lỗi. Sửa: (a) chạy lại Qwen3-4B trên RTX 96 GB với 5 biến thể chính (bỏ kcal/κ vì không thắng ở 14 ô của 2 model, bỏ row_mse vì luôn sụp), ép fp16 cho cùng dtype với baseline T4; job T4 cũ chạy tiếp với `max_retries=0`. (b) Chế độ offline: `assets_kernel.py` (CPU, có internet) dựng model + dữ liệu + wheel ghim phiên bản kèm manifest sha256/revision; kernel RTX/L4 tắt internet, gắn tài nguyên làm `kernel_sources`, header đặt `HF_*_OFFLINE`, cài wheel `--no-index`, lỗi thì dừng hẳn; kernel tài nguyên private trên từng tài khoản (đăng public bị hệ thống quyền chặn); job có model không có trong tài nguyên thì đi thẳng xuống T4; test offline đầu-cuối với cache HF rỗng.
- **Quy tắc:** Trước khi đẩy lại một job lỗi: đọc log, xác định nguyên nhân, sửa cấu hình. Không để bộ điều phối tự retry lỗi không phải hạ tầng. Ước lượng thời gian job phải tính cả pha đắt nhất (κ) nhân số worker.
- Xem thêm: QL-A21, QL-A27

### QL-A25 — Kernel RTX treo RUNNING 2 h; watchdog quá lỏng
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A25
- **Chuyện gì xảy ra:** `acc13/wq-q4b-w4g128-rtx-2` RUNNING 2 h trong khi 6 ô cùng loại trên RTX xong trong 36–54 phút; không có log giữa chừng. Cảnh báo overrun (> 2×est + 0.5 h = 4.5 h) không bắt được vì `est_h=2.0` là ước lượng cho T4/an toàn. Xử lý: `kernels delete` + đưa về TODO cùng tầng RTX (stage_try+1), không tăng `retries` (lỗi hạ tầng).
- **Nguyên nhân:** Ngưỡng treo dựa trên `est_h` cố định.
- **Quy tắc:** Ngưỡng treo dựa trên thời gian đo được của cùng họ job trên cùng tầng (median × 2); RTX q4b đo ≈ 0.7 h → treo khi > 1.5 h. Đưa vào orchestrator (HMM L22/L39: đọc log khi chạy + huỷ bằng SDK).

### QL-A30 — `NO_OUTPUT_TIMEOUT` 600 s quá sát: 18 kernel RTX V11 bị xoá oan
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A30
- **Chuyện gì xảy ra:** Thời gian tới output đầu tiên đo được: RTX 608–615 s, T4 664–697 s, ngưỡng 600 s nằm ngay mép. Thêm 3 kernel nguồn (~20 GB model) và 18 job RTX đẩy cùng lúc (hàng đợi nghẽn, vẫn QUEUED sau 11 phút) → toàn bộ bị xoá và đẩy lại, mất vị trí trong hàng. Sau sửa, job RTX của 3 model mới có output đầu sau 1314–1331 s (≈ 22 phút); lần đẩy lại đo 1927–1937 s.
- **Nguyên nhân:** Ngưỡng lấy số tròn, không theo đo đạc.
- **Quy tắc:** `NO_OUTPUT_TIMEOUT` = 1800 s rồi 3600 s (env `QLAB_NO_OUTPUT_TIMEOUT`). Ngưỡng watchdog phải ≥ 2–3× thời gian đo được (cùng nguyên tắc A25), không lấy số tròn.

### QL-B11 — Watcher nền không bắt bất thường tần suất
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B11 · 07/12/2026
- **Chuyện gì xảy ra:** Watcher chỉ bắt `ERROR/COMPLETE`, không bắt 288 STUCK; phát hiện muộn ~2.5 giờ.
- **Quy tắc:** Watcher phải báo cả khi STUCK/PUSHFAIL vượt ngưỡng, và khi không có `COMPLETE` GPU nào sau thời gian dự kiến.
- Xem thêm: QL-B10

### VQ-4 — `pgrep -f "python X"` trong `bash -c` tự khớp chính nó
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3 "Lưu ý vận hành" · 10/12/2026
- **Chuyện gì xảy ra:** Dùng `pgrep -f "python X"` trong `bash -c` làm vòng chờ thì khớp chính dòng lệnh bash đó.
- **Quy tắc:** Đừng dùng pgrep theo mẫu làm vòng chờ; chờ theo PID hoặc file cờ.
- Xem thêm: HMMREF-R17

## Kế thừa từ HMM-Develop — vận hành (10 mục)

### HMM-GAP-1 — (HMM→qlab) Đẩy lại y nguyên sau lỗi code/OOM chắc chắn lặp lỗi, tốn thêm 7 h GPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 1 (L29, L14, L30); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** qlab A20: đẩy lại cùng cấu hình sau lỗi lặp lại lỗi, tốn thêm 7 h GPU.
- **Quy tắc:** `classify()` trong `orchestrate.py` → CODE / OOM_SUSPECT / INFRA, ghi `ERROR.log`, `retry_on_error` mặc định False với CODE. Trạng thái qlab (README 2026-12-08): **MỘT PHẦN** — có bài học A20/A22, classifier chưa có trong code.

### HMM-OPS-31 — (HMM) Slot GPU bị track khác giữ ~1 h: cần sổ slot chung giữa tiến trình
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L31; ISSUES A83, A91b; `gpu_dispatch.SlotBook`
- **Chuyện gì xảy ra:** Slot bị một track khác giữ ~1 h vì mỗi tiến trình đếm slot riêng.
- **Quy tắc:** File `$SP/gpu_slots.json` khoá `fcntl`; mục > 12.5 h là stale; `cleanup()` chỉ giải phóng khi Kaggle báo kết thúc; đếm cả VM L4 dùng cho CPU. qlab: MỘT PHẦN (`gpu_active` trong bộ nhớ) — mỗi 15 phút `kernels list --mine --page-size 20` theo tài khoản, job ngoài state cũng tính slot.

### HMM-OPS-37 — (HMM) Danh sách tài khoản/cấu hình đóng băng vào state: W17 chỉ đẩy 5/20 phiên
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L37; ISSUES A76
- **Chuyện gì xảy ra:** Sửa plan sau lần chạy đầu không có tác dụng, W17 chỉ đẩy 5/20 phiên.
- **Quy tắc:** Muốn đổi thì sửa STATE. qlab: MỘT PHẦN, có bẫy tương tự (`main()` chỉ thêm id MỚI) — khi khởi động so `cfg` plan với state cho job `TODO`, khác thì `ev("PLAN_DRIFT <id>")` và cập nhật nếu chưa đẩy; job đã đẩy chỉ cảnh báo.

### HMM-OPS-38 — (HMM) Orchestrator khởi động thiếu môi trường; cần canary 5 phút
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L38; ISSUES A74; D38d; `research/sched/orchestrate.py:32`
- **Chuyện gì xảy ra:** Thiếu `SP` làm hàng loạt phiên đẩy nhưng không chạy (A74); HMM sửa bằng `SystemExit` khi thiếu `SP`.
- **Quy tắc:** Từ chối khởi động khi thiếu môi trường; kiểm một kernel chạy thật trong 5 phút. qlab: MỘT PHẦN — sau push đầu, 5 phút không job nào có `seen_output` hoặc RUNNING/QUEUED xác nhận → `ev("CANARY_FAIL")`, dừng push mới.

### HMM-OPS-39 — (HMM) Hai orchestrator cùng chạy một đợt tranh nhau
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L39; ISSUES A97
- **Chuyện gì xảy ra:** Phải giết một tiến trình và nhận lại các phiên của nó.
- **Quy tắc:** qlab: GAP — đầu `main()`: `fcntl.flock(open(WORK+'/orchestrator.lock','w'), LOCK_EX|LOCK_NB)`, thất bại thì `SystemExit("another orchestrator is running")`.

### HMM-OPS-43 — (HMM) Ước lượng chi phí lệch tới 4×: dự báo 150 phút, thực tế 560–720
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L43; ISSUES A57, A98; `research/sched/costs.py`
- **Chuyện gì xảy ra:** A57 dự báo thấp ~2× (sau hiệu chỉnh W3: 157 vs 153 phút); A98 dự báo 150 phút, thực tế 560–720. qlab A20: κ-cal mất 4.8 h ngoài dự kiến.
- **Quy tắc:** Ưu tiên `observed.jsonl` → registry → prior; không trộn wall time song song vào ước lượng nối tiếp; lệch ×2 thì điều tra ngay. qlab: GAP — ghi `qlab/observed.jsonl` khi DONE, `make_plan.py` lấy trung vị theo (job_type, model, accel), thiếu số đo thì prior × 1.5.

### HMM-OPS-47 — (HMM) Trạng thái "unknown" không bao giờ dẫn tới hành động phá huỷ
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L47; ISSUES A70; `gpu_dispatch._poll` (`if st == "unknown": return`)
- **Chuyện gì xảy ra:** A70: hiểu nhầm status khi bị rate-limit dẫn tới đẩy trùng.
- **Quy tắc:** Status không rõ thì chỉ poll lại. qlab: ĐÃ CÓ (B10).
- Xem thêm: HMM-OPS-13

### HMM-OPS-101 — (HMM) Agent phụ chạy tính toán trên container cục bộ thay vì dispatch lên Kaggle
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L101; ISSUES A73; D36
- **Chuyện gì xảy ra:** Agent phụ dùng container cục bộ cho việc nặng (A73).
- **Quy tắc:** Cục bộ chỉ kiểm ≤ 2 ô; mỗi brief cung cấp danh sách dòng job theo từng ô. qlab: GAP (quy trình) — ghi vào brief mẫu.
- Xem thêm: HMM-OPS-67

### HMM-OPS-103 — (HMM) Quá nhiều orchestrator/agent cùng gọi API
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L103; PDF2 §6.7; ISSUES A90
- **Chuyện gì xảy ra:** 7 agent gọi API cùng lúc làm polling trễ (A90).
- **Quy tắc:** Tối đa ~4 orchestrator/agent cùng gọi API. qlab: GAP — kết hợp gate (HMM-OPS-32) và lock (HMM-OPS-39).

### HMM-OPS-104 — (HMM) Giới hạn sử dụng dừng mọi agent cùng lúc
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L104; ISSUES A79; `ke_hoach/VONG_TU_DONG_01_12.md`
- **Chuyện gì xảy ra:** Giới hạn 5 h dừng cả 7 agent, 2–4 h không dispatch (A79).
- **Quy tắc:** State trên đĩa; hẹn check-in sau khi reset; vòng tự động có quy tắc dừng. qlab: MỘT PHẦN.
- Xem thêm: HMM-OPS-40
