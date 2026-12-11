# Lỗi đã mắc — Tài khoản: chia acc, quota, quyền cuộc thi, ẩn danh, token

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 10 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (2 mục)

### QL-A31 — Repo public: tên tài khoản Kaggle phải được ẩn danh ở MỌI nơi, kể cả kết quả tải về sau này
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A31
- **Chuyện gì xảy ra:** Tên thật nằm trong code (`T4_ONLY`), tài liệu, `hmm_ref/` và ~130 file kết quả (`orchestrator_meta.json`, log kernel) mà orchestrator liên tục ghi vào repo, nên sửa một lần không đủ. Lịch sử git cũ vẫn còn tên thật.
- **Nguyên nhân:** Quy tắc theo tài khoản và tên tài khoản được ghi thẳng vào code và artefact trong repo.
- **Quy tắc:** Dùng ánh xạ cố định `accNN` (giống nhánh main); quy tắc phần cứng theo tài khoản để ở `$QLAB_WORK/account_rules.json` (ngoài repo; thiếu file → orchestrator dừng, không im lặng); hook pre-commit cục bộ ẩn danh mọi file được stage và chặn commit nếu còn tên hoặc token. Bản ánh xạ chứa tên thật chỉ để ở scratchpad. Xoá tên khỏi lịch sử chỉ bằng viết lại lịch sử (force-push), cần người dùng đồng ý.
- Xem thêm: QL-A32

### NEW-20261210-1 — Repo public nhưng handoff hướng B/C ghi tên thật tài khoản Kaggle
- **Nguồn:** phát hiện khi sắp xếp repo, 10/12/2026 (`handoff/HANDOFF_WORK.md` §3, `experiments/direction_c/jobs_w*.json`, `experiments/vector_search/kaggle/pushed/`)
- **Chuyện gì xảy ra:** Nhánh `research/query-aware-vector-quant` được gộp vào repo **public** với tên thật các tài khoản teammate. Quy tắc QL-A31 (ẩn danh `accNN`) chỉ được áp dụng ở dòng qlab, chưa áp dụng ở dòng B/C.
- **Nguyên nhân:** mỗi khung chat tự đặt quy ước riêng, không có quy tắc chung đọc ở đầu phiên (nay là `CLAUDE.md`).
- **Quy tắc:** Trước khi commit, `grep` tên tài khoản thật trong file stage. Nếu repo public thì ẩn danh, trừ khi chủ dự án yêu cầu ghi tên (như quy tắc T4 cho `acc67`/`acc60` và chủ dataset `acc66`/`acc99`). Xem thêm: QL-A31, QL-A32.

## Kế thừa từ HMM-Develop — vận hành (5 mục)

### HMM-GAP-4 — (HMM→qlab) Chỉ dùng một nửa năng lực song song vì 1 slot GPU/tài khoản
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 4 (L7, L31); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** qlab B4: `MAX_GPU_PER_ACC` mặc định 1 nên chỉ dùng một nửa năng lực.
- **Quy tắc:** `MAX_GPU_PER_ACC=2` trong code; nhánh `gpu_limit` không tính là lần thử. Trạng thái qlab (README 2026-12-08): **ĐÃ CÓ** (`QLAB_MAX_GPU_PER_ACC=2`).

### HMM-OPS-05 — (HMM) API không chấp nhận được luật competition
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L05; ISSUES A65; `gpu_dispatch.parse_push` → `no_rules`, `SlotBook.mark_no_rules`
- **Chuyện gì xảy ra:** Push bị lỗi "must accept rules"; API chỉ đọc được `userHasEntered`, chấp nhận luật phải làm trên web.
- **Quy tắc:** Lỗi "must accept rules" loại cặp (tài khoản, tầng) vĩnh viễn và không tính là lần thử. qlab: ĐÃ CÓ (`excluded.json`, `STATIC_EXCL`, A19).

### HMM-OPS-07 — (HMM) ~60 lần push hỏng vì tranh slot: mỗi tài khoản tối đa 2 phiên GPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L07; ISSUES A83, A90; `gpu_dispatch.parse_push` → `gpu_limit`, `SlotBook.cooldown`
- **Chuyện gì xảy ra:** ~60 lần push hỏng vì tranh slot; giới hạn 2 phiên GPU batch tính chung RTX + L4 (+ T4).
- **Quy tắc:** "Maximum batch GPU session count" là hết slot, không phải lần thử hỏng: tài khoản nghỉ 300 s, job sang tài khoản khác. qlab (theo 01): (a) mặc định `MAX_GPU_PER_ACC`=2 trong code; (b) `gpu_limit` không tăng `attempt_total`; (c) đếm slot thật bằng `kernels list --mine`. README 2026-12-08: ĐÃ CÓ `QLAB_MAX_GPU_PER_ACC=2`.

### HMM-OPS-08 — (HMM) Hết quota 30 h/tuần là nguyên nhân chính gây tồn đọng (151 job không đẩy được)
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L08; HANDOFF_V9 §0.3.4; ISSUES A93, A97, A99f
- **Chuyện gì xảy ra:** 151 job không được đẩy vì hết quota GPU.
- **Quy tắc:** Không nhân bản GPU "phòng hờ"; hết quota giữa đợt thì chuyển sang CPU nếu được. qlab: MỘT PHẦN (`refresh_quota` 900 s, `quota_stall_check`) — trước mỗi đợt in tổng `est_h × số GPU` so với quota còn lại, cảnh báo > 80%; `pick_account` bỏ tài khoản có `gpu_h_remaining < est_h × 1.3 + 0.3` nhất quán mọi tầng.

### HMM-OPS-46 — (HMM) Tài khoản luôn ra NO_GPU phải rút khỏi vòng quay GPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L46; ISSUES A91a, A94a, A96 (`T4_ONLY`)
- **Chuyện gì xảy ra:** Một số tài khoản luôn nhận máy không GPU.
- **Quy tắc:** Theo dõi sức khoẻ GPU theo tài khoản và cấm tài khoản hỏng. qlab: ĐÃ CÓ (`T4_ONLY`, `nogpu_strikes.json`, 2 strike thì cấm).

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (3 mục)

### QL-A55 — Tên tài khoản Kaggle thật lọt vào ~512 file public (kết quả/log V15–V16)
- **Nguồn:** phiên 10–11/12/2026; `experiments/results/v15-*`, `v16*` (metadata, log), các file quy tắc vận hành.
- **Chuyện gì xảy ra:** orchestrator tải output/log kernel về repo nguyên trạng; slug `user/kernel` và log chứa tên thật → vi phạm QL-A31 trên repo public. Phát hiện bằng `git grep` trước commit báo cáo.
- **Quy tắc:** (1) Trước MỌI commit kết quả: `git grep -iE "<danh sách tên>"` phải rỗng (danh sách chỉ ở scratchpad). (2) Đã ẩn danh thành acc41–acc66; hook pre-commit cục bộ tự ẩn danh + chặn token (hook không theo clone → container mới phải kiểm tay). (3) Lịch sử git cũ vẫn còn tên: xoá cần rewrite history, PHẢI hỏi chủ dự án. (4) CLAUDE.md (file của chủ) còn tên, chưa sửa — hỏi chủ.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A62 — Tài khoản mới chưa chấp nhận luật cuộc thi cấp RTX → PUSHFAIL, chỉ còn T4
- **Nguồn:** V17, 11/12/2026 08:29 UTC. 4/12 tài khoản được giữ lại báo `You must accept this competition's rules before you'll be able to add it as a datasource: generalist-gaming-agent`. Orchestrator tự loại chúng khỏi RTX (EXCLUDE) và giao cho T4.
- **Quy tắc:** khi nhận tài khoản mới, kiểm tra quyền RTX **trước** khi chọn tài khoản giữ lại: đẩy một kernel rỗng gắn competition source, hoặc hỏi chủ dự án. Chọn tài khoản theo (có RTX, quota), không chỉ theo quota. Báo chủ dự án danh sách tài khoản cần bấm accept.
- **Cập nhật 11/12 09:03 UTC (QL-A62):** sau khi chủ dự án báo đã accept, xoá danh sách loại trong `excluded.json` (WORK). Orchestrator đọc lại file ở mỗi lần chọn tài khoản nên **không cần khởi động lại**. Tài khoản chưa accept chỉ mất một lần PUSHFAIL (vài giây) là bị loại lại. Kết quả: 2/4 tài khoản chạy được RTX ngay, 1 tài khoản vẫn chưa accept, 1 tài khoản chưa thử được (đang bận job T4).
- _Có ở nhánh: 17._

### QL-A68 — Tên thật lọt lại vì race: `orchestrator_meta.json` được ghi sau khi đã ẩn danh; bước quét chỉ cảnh báo, không chặn commit
- **Nguồn:** V17, 11/12/2026 ~12:00 UTC, `results/v17-t-l32-w3g128-s2/orchestrator_meta.json` (`"owner"`). Đã chạy lại `anon.sh` và commit bản sửa; bản cũ còn trong lịch sử (không viết lại lịch sử khi chưa được chủ dự án cho phép).
- **Quy tắc:** chỉ commit thư mục kết quả khi orchestrator đã ghi xong (có `orchestrator_meta.json`). Thứ tự bắt buộc: ẩn danh → `git add` → quét tên thật/token **trên phần staged** → có kết quả thì `git reset` và dừng, không commit. Xem QL-A55.
- _Có ở nhánh: 17._
