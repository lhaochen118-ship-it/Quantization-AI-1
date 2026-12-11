# Lỗi đã mắc — Quy trình: bàn giao, tài liệu, giao tiếp, git, vận hành phiên Claude

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 21 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (5 mục)

### QL-B9 — Tiện ích `sleep` dài bị harness chặn
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B9 · 07/12/2026
- **Chuyện gì xảy ra:** Lệnh `sleep` dài trong phiên Claude bị harness chặn.
- **Quy tắc:** Chờ bằng until-loop chạy nền hoặc Monitor.
- Xem thêm: VQ-3

### QL-B13 — Container phiên Claude khởi động lại: bộ điều phối và watcher chết theo
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B13 · 08/12/2026 01:07–01:10 UTC
- **Chuyện gì xảy ra:** ~4 phút không theo dõi. Không mất job: kernel Kaggle chạy độc lập, `state.json` được ghi mỗi vòng lặp (ghi atomic qua `os.replace`).
- **Quy tắc:** Sau mọi thông báo restart container: `pgrep -f orchestrate.py`, kiểm `state.json` + dòng cuối `events.log`, restart bộ điều phối (lệnh chuẩn có `QLAB_SRC_DIR=…/release`) rồi restart watcher. Trạng thái và token phải nằm ở nơi sống sót qua restart.
- Xem thêm: HMMREF-R4

### VQ-3 — Vòng lặp nền trong cloud container chết khi turn kết thúc
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3 "Lưu ý vận hành" · 10/12/2026
- **Chuyện gì xảy ra:** Vòng lặp nền (đẩy job hàng đợi, pull kết quả) trong cloud container chết khi turn của Claude kết thúc.
- **Quy tắc:** Dùng lịch đánh thức (send_later) để đẩy job hàng đợi và pull kết quả; không dùng sleep/poll trong turn.
- Xem thêm: QL-B9

### VQ-7 — Đường dẫn cứng trỏ vào container cũ trong script
- **Nguồn:** `handoff/HANDOFF_WORK.md` §4.3, §6 · 10/12/2026
- **Chuyện gì xảy ra:** `kaggle/build.py`, `collect_msm.py` dùng đường dẫn của cloud container cũ (`/home/user/qvs`, `/home/user/kk/msm_out`, `/home/user/kup/msm`), phải sửa (`src`/`dst`, `experiments/vector_search/qvs/...`) khi chạy lại ở khung chat mới.
- **Nguyên nhân:** Đường dẫn tuyệt đối gắn với một container tạm.
- **Quy tắc:** Dùng đường dẫn tương đối theo repo hoặc tham số/biến môi trường; handoff phải liệt kê mọi đường dẫn cần sửa.

### NEW-20261210-6 — Cùng nhãn "hướng A/B/C" nhưng hai nghĩa khác nhau giữa các đợt
- **Nguồn:** rà soát repo 10/12/2026 (`state/STATUS.md`, `docs/03_deep_dives/` so với `handoff/HANDOFF_RESEARCH.md`)
- **Chuyện gì xảy ra:** Ngày 05/12, A = Tiered Waterfilling. Từ 10/12, A = GPTQ-Babai và C = Tiered Waterfilling. `state/STATUS.md` cũ vẫn ghi "A chính 60%", nên agent đọc lẫn sẽ hiểu sai hướng chính.
- **Nguyên nhân:** mỗi khung chat đặt nhãn lại từ đầu, không tra nhãn đã dùng; file trạng thái cũ không được đánh dấu là đã cũ.
- **Quy tắc:** Đặt tên hướng bằng tên mô tả (vd "vector-search-qaware"), không chỉ dùng chữ cái. File trạng thái bị thay thế phải có dòng "Đã cũ" ở đầu, trỏ tới file mới.

## Kế thừa từ HMM-Develop — vận hành (7 mục)

### HMM-OPS-27 — (HMM) Container điều phối 4 vCPU / ~16 GB, restart bất cứ lúc nào, repo clone nông
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L27; ISSUES A30, A40, A47; PDF2 §1
- **Chuyện gì xảy ra:** Truy vết lịch sử sai/thiếu vì repo clone nông; container restart và thiếu thư viện.
- **Quy tắc:** Chạy `git fetch --unshallow` trước mọi truy vết và `pip install -r requirements.txt`. qlab: MỘT PHẦN (B13 restart) — thêm vào checklist và `release.py`: nếu `git rev-parse --is-shallow-repository` = true thì cảnh báo.

### HMM-OPS-40 — (HMM) Giới hạn sử dụng 5 h dừng cả 7 agent, 2–4 h không dispatch
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L40; ISSUES A79; PDF2 §4 bước 5; `ke_hoach/VONG_TU_DONG_01_12.md`
- **Chuyện gì xảy ra:** Giới hạn 5 h dừng cả 7 agent; 2–4 h không dispatch.
- **Quy tắc:** Chờ bằng watcher timeout dài; trước khi dừng phiên hẹn check-in bằng `send_later` hoặc tác vụ lịch sau thời điểm reset; lệnh resume chuẩn ghi trong README. qlab: MỘT PHẦN (B9, B11).

### HMM-OPS-81 — (HMM) `git add -A` khi agent khác đang sửa
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L81; ISSUES A77
- **Chuyện gì xảy ra:** Stage nhầm file của agent khác (A77).
- **Quy tắc:** Stage file theo đường dẫn tường minh. qlab: GAP (quy trình) — thêm vào checklist.

### HMM-OPS-91 — (HMM) Dữ liệu chỉ có trong scratchpad mất khi đổi container
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L91; ISSUES A67, A93, A94b; `kaggle/v9_sota/v9s_recover.py`; HANDOFF_V9 §0.3.5
- **Chuyện gì xảy ra:** Input/state trong scratchpad bị mất; phải dựng lại byte-identical từ output Kaggle.
- **Quy tắc:** State để ở chỗ bền và có công cụ khôi phục. qlab: GAP — `QLAB_WORK` mặc định `/tmp/qlab_work` (`state.json`, `events.log`, `nogpu.json`, `excluded.json`): đổi sang `experiments/qlab/work/` (gitignored) hoặc sao lưu `state.json` + ledger sau mỗi DONE; commit `results/` sớm.

### HMM-OPS-92 — (HMM) Chạy đè báo cáo đã commit khi thiếu dữ liệu nguồn
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L92; HANDOFF_V9 §0.3.10
- **Chuyện gì xảy ra:** Báo cáo đã commit bị ghi đè bằng bản sinh từ dữ liệu thiếu.
- **Quy tắc:** qlab: GAP (quy trình) — `analyze.py` không ghi đè báo cáo nếu số dòng đầu vào ít hơn lần trước (so với số dòng cũ lưu trong header báo cáo).

### HMM-OPS-93 — (HMM) Container restart giết mọi tiến trình cục bộ
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L93; ISSUES A79, A86, A93
- **Chuyện gì xảy ra:** Restart giết mọi tiến trình; scratchpad và secret có thể còn hoặc mất.
- **Quy tắc:** Luôn có một lệnh resume duy nhất. qlab: ĐÃ CÓ (B13); bổ sung HMM-OPS-91.

### HMM-OPS-105 — (HMM) Build từ code chung khi agent khác đang sửa
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L105; ISSUES A77
- **Chuyện gì xảy ra:** Thay đổi chưa rà của agent khác lọt vào build/commit (A77).
- **Quy tắc:** Stage tường minh và chỉ build từ commit đã rà diff. qlab: GAP — `release.py` từ chối (tối thiểu cảnh báo) khi `git status --porcelain experiments/qlab` có file chưa commit của người khác. Xem thêm: HMM-OPS-81.

## Kế thừa từ HMM-Develop — phương pháp (3 mục)

### HMM-M-1H-12 — `git add -A` đưa file không mong muốn vào commit (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L61 (A77)
- **Chuyện gì xảy ra:** HMM ghi sự cố A77 do staging không rõ ràng. Quant: cần kiểm lại.
- **Quy tắc:** Stage file theo danh sách, không `git add -A`; kết quả lớn (`nll_*.pt`) không vào git.

### HMM-MGAP-7 — Hồ sơ sống của Quant trống hoặc cũ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 7 — mức *Vừa* (nhưng rẻ)
- **Chuyện gì xảy ra:** `state/hypotheses/`, `state/experiments/` rỗng; `state/negative_results.md`, `state/claim_sheet.md` chưa có; STATUS/budget cũ.
- **Quy tắc:** Điền các file này trước wave tiếp theo. Xem thêm: HMM-M-1C-5, HMM-M-1H-1, HMM-M-1H-4, HMM-M-1H-5, HMM-M-1I-1.

### HMM-MGAP-13 — Thiếu kỷ luật quy trình quanh wave (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 13 — mức *Nhẹ*
- **Chuyện gì xảy ra:** Chưa có quy tắc không đọc kết quả từng phần, review code độc lập trước wave lớn, canary mỗi wave, handoff hợp nhất.
- **Quy tắc:** Áp dụng cả bốn quy tắc. Xem thêm: HMM-M-1B-2, HMM-M-1G-9, HMM-M-1H-6, HMM-M-1H-9.

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (6 mục)

### QL-A54 — Job V16 cho một mô hình chưa stage offline được gắn `no_t4`/`rtx_only`, nằm TODO vô thời hạn
- **Nguồn:** V16, 2026-12-10 19:05–21:30 UTC. `v16-fe-l32-*` và `v16w3-agg-l32-*` (unsloth/Llama-3.2-3B) đứng ở TODO hơn 2 giờ. `offline_ok` trả False vì mô hình không có trong `assets.json`. RTX tắt internet nên không tải được; V15 chạy mô hình này bằng `t4_only`.
- **Quy tắc:** khi sinh plan mới, mỗi job RTX phải qua kiểm tra `offline_ok(job)` ngay trong `make_plan_*` hoặc ở bước xem trước. Một job nằm TODO quá 30 phút mà vẫn có slot trống thì phải đọc nhánh chọn tài khoản để tìm lý do, không chờ thêm.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A56 — Lỗi tổng quát phiên V15–V16: "sửa một chỗ, quên chỗ tương tự" (bao trùm QL-A52–A55, A58–A60)
- **Nguồn:** phiên 10–11/12/2026 (V15–V16).
- **Chuyện gì xảy ra (các biểu hiện):**
  - (a) đường dẫn gắn session id trong test → release hỏng khi phiên đổi (A52);
  - (b) hai cờ mâu thuẫn trong plan (`t4_ok` và `no_t4`), cờ sai thắng → job OOM trên T4 **hai lần**: lần đầu requeue mà không sửa logic ưu tiên (A53);
  - (c) job RTX cho mô hình chưa stage offline nằm TODO vô hạn, không ai báo (A54);
  - (d) ẩn danh tên tài khoản bằng danh sách tay → sót 1 tên (`acc67`) trong file quy tắc, phát hiện ở lượt rà sau (A55);
  - (e) script phân tích KeyError khi biến thể tuỳ chọn (oracle) vắng;
  - (f) chỉ mục README/“Tổng: N mục”/bảng trạng thái DIRECTIONS không cập nhật sau khi thêm mục — phải rà 3 lượt mới đủ.
- **Nguyên nhân chung:** sửa triệu chứng tại chỗ, không tìm mọi nơi cùng loại; không có kiểm tra tự động cho bất biến.
- **Quy tắc:**
  1. Sửa lỗi = sửa nguyên nhân + `grep` mọi chỗ cùng mẫu (script anh em, plan, state, tài liệu) + thêm test/assert cho bất biến. Requeue mà chưa sửa logic là CẤM.
  2. Không dùng đường dẫn chứa id phiên/container trong code commit; dùng glob/biến môi trường.
  3. Cờ plan mâu thuẫn → assert khi dựng plan (`no_t4` thắng mọi cờ T4).
  4. Mọi job phải khả thi ở ít nhất một tầng có tài khoản; job TODO > 30 phút mà không có tài khoản khả thi → cảnh báo trong events.
  5. Danh sách bí mật/tên phải sinh từ nguồn đầy đủ (account_rules + assets + mapping), và kiểm bằng `git grep` với TẤT CẢ tên trước commit.
  6. Phân tích: biến thể tuỳ chọn phải `.get()`; chạy analyze sau mỗi lần tải kết quả.
  7. Thêm mục kinh nghiệm/finding ⇒ cùng lúc cập nhật README chỉ mục, dòng "Tổng", bảng trạng thái, HANDOFF.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A57 — Container khởi động lại giết orchestrator và vòng auto-commit; slot trống, kết quả không commit
- **Nguồn:** phiên 10–11/12/2026: container khởi động lại ~23:49, ~01:15, trước 01:42 và trước 02:42 UTC (uptime 0 phút). `/tmp/qlab_work` và scratchpad VẪN CÒN sau reboot (state không mất), chỉ tiến trình chết.
- **Chuyện gì xảy ra:** tiến trình nền chết im lặng (không có CRASH trong events.log). Orchestrator chỉ được bật lại ở lượt check-in hằng giờ → tới ~1 giờ không đẩy job mới; vòng auto-commit không được bật lại → kết quả nằm chưa commit.
- **Quy tắc:**
  1. Mỗi lượt (check-in, tin nhắn người dùng) việc ĐẦU TIÊN: `pgrep -f "python3 orchestrate.py"`; chết → bật lại ngay bằng `experiments/qlab/ops/start_orch.sh` (state trong `/tmp/qlab_work` vẫn còn nếu chỉ restart tiến trình).
  2. Bật lại cả vòng auto-commit cùng lúc.
  3. Check-in dày hơn (≤ 30 phút) khi còn job đang chạy và slot trống.
  7. **Nguyên nhân gốc (xác nhận 11/12 03:42):** container bị thu hồi khi phiên chat rảnh. Lần nào cũng uptime 0 phút ở đầu lượt, và dòng QUOTA cuối cùng chỉ cách lúc lượt trước kết thúc vài phút. Vậy orchestrator CHỈ sống trong lúc có lượt chat; giữa các lượt không có gì đẩy job hay tải kết quả. Hệ quả: job Kaggle vẫn chạy, nhưng slot trống không được lấp. Muốn lấp slot liên tục thì cần check-in dày (≤ 15–30 phút) hoặc chạy orchestrator ở môi trường bền (máy chủ dự án, Kaggle CPU kernel).
  6. Orchestrator từng khởi động với **0 tài khoản** (10/12 16:14 UTC, quên `QLAB_ACC_ENV`), mất 3 phút mới phát hiện. `ops/start_orch.sh` nay từ chối chạy khi `QLAB_ACC_ENV` rỗng; sau mỗi lần khởi động phải đọc dòng START và kiểm số tài khoản = số mong đợi (25).
  5. Kết quả phân tích, script chẩn đoán và dữ liệu giá trị KHÔNG được chỉ nằm trong scratchpad: đưa vào repo ngay khi có (đã sót `diag/` của Master Plan tới lượt rà thứ 4).
  4. Slot trống phải được lấp ngay (quy tắc lần 4, mục 5 trong `quy_tac_van_hanh/01`): plan đợt kế phải chuẩn bị trước khi đợt hiện tại cạn, không chờ hết đợt mới viết plan.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A60 — Dùng `sleep` tiền cảnh để chờ kết quả trong turn: bị chặn 4 lần, phí lượt
- **Nguồn:** transcript phiên 10–11/12/2026 (4 lần `Blocked: sleep 60/100 followed by …`).
- **Chuyện gì xảy ra:** muốn chờ kernel hoặc log rồi đọc tiếp nên gõ `sleep N; tail …`. Môi trường chặn lệnh sleep tiền cảnh nên mất lượt và phải viết lại lệnh.
- **Quy tắc:** không bao giờ sleep hoặc poll trong turn. Chờ bằng tiến trình nền (`run_in_background`, vòng `until` trong Monitor), lịch hẹn (`send_later`), hoặc check-in hằng giờ. Kết thúc turn và để sự kiện đánh thức.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A61 — Thêm job vào plan trong lúc orchestrator đang chạy với release cũ → job loại mới lỗi CODE ngay
- **Nguồn:** V17, 11/12/2026 08:39 UTC. Năm job `v17-e06-*` (job CPU loại `estsem` mới) được đưa vào `plan_v17.json` rồi orchestrator khởi động lại (sau khi worker restart, QL-A57), trước khi release có `job_estsem` xong. Cả 5 job lỗi `KeyError: 'estsem'`, chuyển NEEDS_FIX.
- **Thiệt hại:** chỉ vài phút CPU Kaggle miễn phí. NEEDS_FIX tự đẩy lại khi release_sha đổi. Nhưng với job GPU, lỗi này sẽ đốt slot và hàng đợi RTX.
- **Quy tắc:** chỉ ghi job dùng loại job / tính năng mới vào plan **sau khi** release chứa code đó đã xanh, hoặc đánh dấu `after` theo một job mốc. Trước khi khởi động lại orchestrator, kiểm tra mọi `cfg.job` trong plan đều có trong release (`grep "\"<job>\":" release/jobs.py`).
- _Có ở nhánh: 17._

### QL-A69 — Commit lúc orchestrator đang tải kết quả: file `.kaggle-partial` và thư mục job dở dang lọt vào commit
- **Nguồn:** V17, 11/12/2026 13:47 UTC, `v17-e11-l8-w2g64-s0/dr_curves.pt.kaggle-partial` (đã gỡ, thêm `*.kaggle-partial` vào gitignore).
- **Quy tắc:** chỉ `git add` thư mục kết quả đã có `orchestrator_meta.json` (orchestrator ghi file này cuối cùng); không dùng `git add -A experiments/results` mù. Cùng gốc với QL-A68.
- _Có ở nhánh: 17._
