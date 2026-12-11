# Cách làm hay — Chia luồng / chia việc: điều phối, lập lịch, retry, watchdog, nhiều agent

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 25 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (8 mục)

### CQ-4 — Hàng đợi job trong `jobs_w*.json` với `account: null`
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` "Việc đang chạy"; `handoff/HANDOFF_WORK.md` §4.2 · 10/12/2026
- **Cách làm:** Mỗi đợt job là một file `jobs_w1..w4.json` (account/owner/tham số). Job chưa đẩy để `account: null`; khi có phiên trống thì gán account/owner rồi `launch.py push`. `launch.py status/pull <file>` theo dõi và thu theo đợt.
- **Quy tắc:** Giữ danh sách job và trạng thái gán tài khoản trong file khai báo, để khung chat sau biết job nào chưa có output.

### HMMREF-Q15 — Chia việc đa tài khoản bằng `plan.py` → `orchestrate.py`
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §3 "Chia việc đa tài khoản"
- **Cách làm:** Chuẩn từ 29/11: `research/sched/plan.py` → `research/sched/orchestrate.py` (thu và merge tự động); chiến lược ở `research/reports/CHIEN_LUOC_CHIA_VIEC.md`. Cách cũ `dispatch_e18_wave.py` chỉ để tra cứu. Runner L4×4 theo dõi bằng `kaggle/l4x4/monitor.py`; test runner `kaggle/l4x4/test_runner_local.py`, `test_extract_local.py` (PASS 28/11).
- **Quy tắc:** Dùng một bộ lập lịch + bộ điều phối chung có thu/merge tự động, không đẩy job tay theo đợt.

### QL-A27 — Cài phân loại lỗi vào orchestrator (`classify_error`)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A27
- **Cách làm:** `classify_error(job)` đọc log của đúng lần thử này (`kaggle_log.txt`, `<slug>.log`, `run.log`; bỏ log lần cũ cùng thư mục): `OOM_SUSPECT` (`rc=-9`/SIGKILL/Killed/OOM/hết đĩa) → `NEEDS_FIX`, chờ người quyết; `CODE` (có Python traceback) → `NEEDS_FIX`, tự đưa lại TODO khi `release_sha` (sha256 của release qlab.py+jobs.py, ghi lúc push) đổi, tối đa `max_retries+2` lần sau sửa; `INFRA` (còn lại) → retry như cũ. Ghi `ERROR_CLASS.txt` + dòng lỗi cuối; sự kiện `NEEDS_FIX`/`FIXED-REQUEUE`. Kiểm trên log thật của 4 sự cố (Fisher A22, dataset gz A24, cholesky A26 → CODE; T4 SIGKILL → OOM_SUSPECT) + unit test luồng requeue.
- **Quy tắc:** Orchestrator phải phân loại lỗi trước khi retry: chỉ tự retry lỗi hạ tầng; lỗi code chỉ chạy lại khi release đã đổi.
- Xem thêm: QL-A20, QL-A22, QL-A26

### QL-CHK-6 — Restart bộ điều phối với lệnh chuẩn
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 6
- **Cách làm:** Restart với `QLAB_SRC_DIR=…/release`, `QLAB_MAX_GPU_PER_ACC=2`; kiểm dòng `START` và `PUSH` đầu tiên.
- **Quy tắc:** Sau restart luôn xác nhận dòng `START`/`PUSH` đầu tiên trong log.

### QL-CHK-7 — Kiểm lỗi sớm sau ~3 phút
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 7
- **Cách làm:** Sau ~3 phút xem có `ERROR`/`FAILED` sớm không và đọc ngay `run.log` của job lỗi.
- **Quy tắc:** Không bỏ đi sau khi đẩy; kiểm lỗi sớm trong vài phút đầu.

### QL-CHK-10 — Watcher theo dõi tần suất bất thường
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 10
- **Cách làm:** Watcher theo dõi cả tần suất STUCK/PUSHFAIL/RATELIMIT, không chỉ ERROR/COMPLETE.
- **Quy tắc:** Đặt ngưỡng cảnh báo cho tần suất sự kiện bất thường.
- Xem thêm: QL-B11

### QL-CHK-13 — Sửa bộ điều phối: chạy ≥ 1 vòng `main()` với Kaggle giả lập
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 13
- **Cách làm:** Chạy ≥ 1 vòng `main()` với Kaggle giả lập trên bản sao `state.json` thật trước khi restart (A15).
- **Quy tắc:** Không restart bộ điều phối đã sửa khi chưa qua vòng `main()` giả lập.
- Xem thêm: QL-A15

### NEW-20261210-5 — Chính sách vòng GPU nằm trong code và có test riêng
- **Nguồn:** `experiments/qlab/orchestrate.py`, `test_orchestrate_policy.py`, 10/12/2026
- **Cách làm:** Quy tắc của chủ dự án (RTX 5×15 phút → `code_check` → L4 5×15 phút → RTX; T4 chỉ cho `t4_ok`; 2 GPU + 5 CPU mỗi tài khoản, lấp đầy từng tài khoản) được cài trong `advance_stage`/`pick_account`. Test không cần torch hay Kaggle kiểm tra đúng chuỗi tầng, kiểm tra code khi release hỏng, và thứ tự lấp slot.
- **Quy tắc:** Đổi quy tắc vận hành thì sửa cả `quy_tac_van_hanh/`, code và test trong cùng một commit.

## Kế thừa từ HMM-Develop — vận hành (16 mục)

### HMM-CORE-3 — (HMM) Leo thang tầng GPU có giới hạn
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 3
- **Cách làm:** RTX ×3 → L4 ×3 → T4; sau 10 phút không có output thì huỷ và đẩy lại; tài khoản không có grant bị loại khỏi tầng đó, không đếm là lỗi.
- **Quy tắc:** Mỗi tầng có số lần thử cố định, quá thì hạ tầng.
- Xem thêm: HMM-OPS-25

### HMM-CORE-4 — (HMM) Phân loại lỗi trước khi retry
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 4
- **Cách làm:** Lỗi code hay OOM tất định → không đẩy lại y nguyên; chỉ retry lỗi hạ tầng.
- **Quy tắc:** Mọi kết thúc bất thường phải qua bộ phân loại trước khi quyết định retry.
- Xem thêm: HMM-OPS-29, HMM-GAP-1

### HMM-GAP-11 — (HMM→qlab) Khoá một orchestrator duy nhất và canary 5 phút
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 11 (L39, L38)
- **Cách làm:** `flock` trên `orchestrator.lock` + kiểm có kernel chạy thật trong 5 phút sau push đầu.
- **Quy tắc:** Áp dụng như HMM-OPS-38/39. Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu trạng thái mới.

### HMM-GAP-15 — (HMM→qlab) Cờ `no_t4`/`min_vcpu`, cảnh báo `PLAN_DRIFT`, nhân bản straggler có giới hạn quota
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 15 (L26, L37, L35)
- **Cách làm:** Ba cải tiến lập lịch: không hạ job nặng CPU xuống T4, cảnh báo plan lệch state, nhân bản job chậm khi còn quota.
- **Quy tắc:** Áp dụng như HMM-OPS-26/37/35. Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu.

### HMM-OPS-25 — (HMM) Quy tắc 10 phút: không có output sau push thì coi là kẹt
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L25; `HANDOFF_CCBF.md` §0.3; `gpu_dispatch._poll` (`no_output_s`, outcome `stuck`)
- **Cách làm:** 10 phút sau push không có output → huỷ rồi đẩy lại hoặc chuyển tầng.
- **Quy tắc:** qlab: ĐÃ CÓ (`NO_OUTPUT_TIMEOUT`, chỉ khi status xác nhận QUEUED ở chặng chưa cuối).

### HMM-OPS-28 — (HMM) State nguyên tử; resume bằng cách chạy lại đúng lệnh cũ
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L28; ISSUES A79, A86, A99g; `research/sched/orchestrate.py` (`atomic_json`)
- **Cách làm:** State ghi nguyên tử; sống sót 3 lần restart trong 24 h bằng cách chạy lại lệnh cũ.
- **Quy tắc:** qlab: ĐÃ CÓ (B13: `save_state` qua `os.replace`). Xem thêm HMM-OPS-91 (vị trí `QLAB_WORK`).

### HMM-OPS-29 — (HMM) Phân loại lỗi hạ tầng và lỗi code
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L29; `gpu_dispatch.judge()`, `_end(cat="code")`
- **Cách làm:** Hạ tầng → đẩy lại: NO_GPU, không output 10 phút, bị huỷ từ ngoài, OOM/kill không traceback, lỗi trước guard. Code → dừng, ghi `ERROR.log`: traceback sau `GPU_OK`, `SyntaxError`, rc ≠ 0 sau `GPU_OK`, hết giờ.
- **Quy tắc:** qlab: GAP ưu tiên cao (đang `retries += 1`, `retry_on_error=True`) — `classify(txt)`: traceback sau guard OK → `CODE` → `FAILED` + 60 dòng cuối vào `results/<id>/ERROR.log`; `rc=-9`/`137`/`Killed` không traceback → `OOM_SUSPECT` (chỉ retry khi đổi cấu hình: tầng lớn hơn, `nworkers//2`, `big_gpu_workers=1`); `CUDA out of memory` → `CODE_OOM` → `FAILED`; không có dòng guard OK → hạ tầng, requeue.

### HMM-OPS-30 — (HMM) Phân loại kết quả push theo nhóm
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L30; `gpu_dispatch.parse_push`, `_push`
- **Cách làm:** `ok` / `gpu_limit` / `no_rules` / `rate` / `config` / `transient`; `transient` đưa tài khoản vào `avoid`, tối đa `MAX_PUSH_ERRORS`.
- **Quy tắc:** qlab: GAP (gộp thành pushfail + cooldown 300) — `rate` → dừng mọi push 90 s; `transient` → `j["avoid"]`.

### HMM-OPS-34 — (HMM) Ghi ledger cho mỗi lần thử
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L34; `gpu_dispatch._ledger`; `research/sched/gpu_ledger.jsonl` (156 dòng)
- **Cách làm:** Mỗi lần thử một dòng: account, kernel, tier, machine, gpu_names, queue_s, run_s, outcome, reason, attempt, replica; A96 được chẩn đoán từ ledger.
- **Quy tắc:** qlab: GAP — `ledger(job, outcome, reason)` ở mọi nhánh kết thúc (COMPLETE, ERROR, STUCK, REQUEUE, FAILED), append + `flock` vào `WORK/gpu_ledger.jsonl`, `queue_s = started_at − pushed_at`, `run_s = now − started_at`.

### HMM-OPS-35 — (HMM) Nhân bản job chậm (straggler) có giới hạn
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L35; `gpu_dispatch._replicate_stragglers`; D33, D38b
- **Cách làm:** Job chạy > 2× trung vị (hoặc 2× `expect_min`) và không còn job chờ → đẩy MỘT bản sao sang tài khoản khác; bản về trước thắng, bản kia huỷ, không nhập.
- **Quy tắc:** Không nhân bản "phòng hờ". qlab: GAP tuỳ chọn — chỉ khi TODO rỗng, tài khoản đích còn ≥ 2× `est_h` quota, job chạy > 2× `est_h`; cần cancel (OPS-21) và thư mục theo attempt (OPS-88) trước.

### HMM-OPS-36 — (HMM) Phụ thuộc giữa job (`after`) và tự nối chặng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L36; `research/sched/orchestrate.py`; D38c
- **Cách làm:** Chặng 2 được dispatch bằng script ngay khi output chặng 1 về, không chờ người poll.
- **Quy tắc:** qlab: ĐÃ CÓ (`after` trong `main()`).

### HMM-OPS-44 — (HMM) Lập kế hoạch theo LPT
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L44; `research/sched/plan.py`; ISSUES A81; `CHIEN_LUOC_CHIA_VIEC.md`
- **Cách làm:** Job dài đẩy trước; job nặng chạy một mình; dùng ít tài khoản nhất trong 5% makespan tốt nhất (D16); job vượt giới hạn phiên báo `Infeasible` thay vì crash.
- **Quy tắc:** qlab: MỘT PHẦN — sắp TODO theo `(prio, -est_h)`; `make_plan.py` báo lỗi nếu `est_h > 11` cho job trên T4.

### HMM-OPS-45 — (HMM) Thử lại một lần trên TÀI KHOẢN KHÁC, sau đó FAILED
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L45; `research/sched/orchestrate.py` (`avoid`, `attempts >= 2`)
- **Cách làm:** Ứng viên sắp theo `avoid` và `used_by_job`.
- **Quy tắc:** qlab: GAP — `j.setdefault("avoid", []).append(owner)` khi lỗi hạ tầng; `pick_account` sắp theo `(acc in avoid, acc in used_by_job, priority)`.

### HMM-OPS-56 — (HMM) Kích cỡ đơn vị việc cho cân bằng tải
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L56; `CHIEN_LUOC_TOI_UU_GPU_L4x4.md`; `kaggle/l4x4/common.py`
- **Cách làm:** 30 s ≤ thời gian một unit ≤ 0.05 × thời gian tính; số unit ≥ 10 × số worker; WPG ≤ vCPU // (3 × số GPU).
- **Quy tắc:** qlab: MỘT PHẦN (đơn vị = biến thể, hàng giờ, 2–6 biến thể/job) — với L4×4 ưu tiên job ≥ 8 biến thể hoặc gộp nhiều model nhỏ; `big_gpu_workers` cho RTX đã có.

### HMM-OPS-89 — (HMM) Watcher báo cả tần suất bất thường, không chỉ ERROR/COMPLETE
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L89; qlab B11; `kaggle/l4x4/monitor.py`
- **Cách làm:** Watcher theo dõi tỉ lệ sự kiện, không chỉ trạng thái cuối.
- **Quy tắc:** qlab: ĐÃ CÓ (B11); bổ sung ngưỡng từ ledger: tỉ lệ stuck theo tầng trong 1 h > 50% thì báo.

### HMM-OPS-108 — (HMM) Một điều phối viên với nhiều track, mỗi track state và wave tag riêng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L108; ISSUES A90, A91b; HANDOFF_V10 §0.6
- **Cách làm:** Phân vai một điều phối viên; slot GPU dùng chung qua sổ slot.
- **Quy tắc:** qlab: GAP khi chạy song song nhiều track; cần sổ slot (OPS-31) và gate API (OPS-32).

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (1 mục)

### QL-G-V16-3 — Lấp slot liên tục: đẩy job mới ngay khi một phiên kết thúc
- **Nguồn:** chủ dự án 11/12/2026; V16 wave 2→4.
- **Cách làm:** orchestrator quét mỗi POLL=30 s, slot nào trống thì đẩy job TODO kế tiếp (fill-first theo tài khoản). Plan đợt sau được viết và nạp (`QLAB_PLAN`, job mới append) khi đợt hiện tại còn ~20% job, không đợi đợt cạn.
- **Quy tắc:** không bao giờ chờ cả đợt xong mới đẩy; mỗi lượt check-in đếm slot trống × tài khoản, nếu > 0 mà hàng TODO rỗng thì viết job tiếp theo ngay.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._
