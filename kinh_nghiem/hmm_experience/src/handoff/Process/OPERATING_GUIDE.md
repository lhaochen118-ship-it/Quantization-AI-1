# Hướng dẫn vận hành (Process/) — từ container trống đến một đợt chạy

*Ngày 29/11/2026, cập nhật 01/12/2026 (quy trình đợt bằng worktree, đã chạy thật 3 lần: W0, W1, W3 — 205 phiên, 0 lỗi). Mọi lệnh đã chạy thử.*

*Chi tiết chiến lược:*

- *`research/reports/CHIEN_LUOC_CHIA_VIEC.md`: chia việc giữa phiên và tài khoản;*
- *`research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`: bên trong một phiên L4 x4.*

## 1. Khởi tạo container mới

```bash
git fetch origin hmm-core-localization && git checkout hmm-core-localization
export SP=<scratchpad của phiên>                      # mọi file tạm, token, feature bank ở đây
python3 tests/test_hmm_core.py                         # Gate G0 — phải PASS trước mọi thí nghiệm
python3 research/sched/test_sched.py                   # bộ lập lịch + điều phối
python3 kaggle/l4x4/test_runner_local.py && python3 kaggle/l4x4/test_extract_local.py   # runner GPU (CPU test)
```

**Token Kaggle (người dùng cấp):**

- File `$SP/secrets/accounts.tsv`, mỗi dòng `username<TAB>KAGGLE_API_TOKEN`, chạy `chmod 600`.
- Wrapper: `cp research/handoff_v4/tools/kag.sh $SP/kag.sh && chmod +x $SP/kag.sh` (cần env `SP`).
- Kaggle CLI phải có sẵn (`kaggle --version`, đã dùng bản 2.2.x).
- **Không bao giờ** in, commit hay ghi log token.

## 2. Feature bank (khoảng 19 GB; HMM chạy CPU trên đó)

```bash
export HMMLOC_FB=$SP/fb
python3 handoff/Process/fetch_feature_bank.py --list            # dataset nào cấp thư mục nào
python3 handoff/Process/fetch_feature_bank.py                   # tải mọi dataset public + dựng $HMMLOC_FB (hợp nhất theo file)
python3 handoff/Process/fetch_feature_bank.py --only stlucia-vpr-dump   # hoặc từng phần
```

- **Không dời hay xoá `$SP/fbsrc`.** Feature bank là symlink trỏ vào đó.
- Kiểm chứng (29/11): cài `stlucia-vpr-dump` theo cách này cho kết quả trùng run 20261128-423.
- Không nằm trong dataset public:
    - `hmm-k12-seqvlad/dump/seqvlad_raw` (chỉ cho B11 SeqVLAD): output kernel `hmm-k12-seqvlad-*` trên các tài khoản đã chạy, xem `RESOURCE_LEDGER.md`;
    - phần video-rate của k01 ngoài `hmm-featbank-extra`.
- Kiểm môi trường bằng một ô nhanh: `python3 -m hmmloc.exp.e07_motionev qut-sb netvlad 0`. Kỳ vọng single 0.225, OURS 0.825.

## 3. Chạy một đợt CPU (luôn qua bộ lập lịch, không chia tay)

**Quy trình đã dùng cho W0, W1, W3 (30/11):** mỗi đợt chạy từ một **worktree** cố định ở commit đã khoá protocol, để
nhánh chính vẫn sửa được trong khi đợt chạy (A53).

```bash
git status --short                                      # phải sạch; protocol đã khoá và push
python3 research/sched/waves/w3_jobs.py > research/sched/waves/jobs_<w>.txt     # mẫu: một dòng "module args" mỗi job
git worktree add --detach $SP/wt_<w> HEAD               # đợt chạy từ commit này
cd $SP/wt_<w>
python3 research/sched/plan.py research/sched/waves/jobs_<w>.txt $SP/plan_<w>.json    # D16: đọc tài khoản từ $SP/secrets/accounts.tsv, theo thứ tự ưu tiên, dùng ít nhất
nohup env SP=$SP python3 research/sched/orchestrate.py $SP/plan_<w>.json $SP/orch --wave <w> --kag $SP/kag.sh \
      --scratch $SP/orch >> $SP/orch_<w>.log 2>&1 &     # chạy lại đúng lệnh này nếu container khởi động lại
grep -E "done|error|FAILED|finished" $SP/orch_<w>.log   # theo dõi; chờ bằng watcher timeout dài, không poll dày
```

- Chỉ push nhánh `hmm-core-localization`. Nhánh `claude/nice-fermi-l7bzd6` đã đóng băng từ 30/11.

- **Chính sách tài khoản (D16):**
    - planner tự chọn **ít tài khoản nhất** theo thứ tự acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại (`research/sched/accounts.py`);
    - cần nhiều hơn số tài khoản đã cấp thì hỏi người dùng.
- **Container khởi động lại:** chạy **lại đúng lệnh** `orchestrate.py`. Bộ điều phối đọc state, gắn lại phiên đang chạy, không đẩy trùng.
- **Job tại chỗ** (`local_jobs` trong plan, khi đã có `HMMLOC_FB`): `OMP_NUM_THREADS=1 bash research/run_queue.sh 4 <file>`.
- Mô hình chi phí đã kiểm: W3 dự báo 157 phút, chạy 153 phút (A57 đã sửa).

## 4. Chạy GPU (5 tài khoản GPU, D13)

- Đọc `CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (T0–T10, runbook C1) trước.
- Build bằng `kaggle/l4x4/build.py ... [--smoke] [--public]`; trích xuất: `build_extract.py`.
- Smoke trên L4 trước. Theo dõi bằng `kaggle/l4x4/monitor.py`.
- Kernel public: phiên CPU khai báo `"after": ["owner/slug"]` trong plan để chờ kernel đó xong (C7).
- Ghi GPU-giờ vào `research/sched/gpu_ledger.jsonl`: `{"account", "kernel", "start_utc", "wall_min", "gpus"}`.

## 5. Sau mỗi đợt

**Gộp đợt (bắt buộc, A53):**

```bash
cd <repo chính>; SP=$SP bash research/sched/waves/consolidate.sh <w>     # nhập từ $SP/wt_<w>, đánh số lại run_id
```

Sau đó kiểm:

- số dòng mới = số job có registry (E41 không ghi dòng);
- không có ô trùng;
- `git_commit` = commit khoá;
- so từng byte thư mục run với `$SP/orch/cpu/out_<slug>/jobs/*/research/runs/<remote_run_id>`.

Rồi chạy script quyết định đã khoá **một lần** trên tập đầy đủ (ví dụ `research/audit/stats_e52.py`).

```bash
python3 research/make_newds_table.py; python3 research/make_offline_table.py; python3 research/make_native_table.py
python3 research/handoff_v4/make_all_results.py
python3 automation/md2pdf_chrome.py <file.md> <file.pdf>        # danh sách: dòng trống trước, lồng thụt 4 dấu cách
SP=$SP python3 handoff/Process/build_ledger.py; python3 handoff/Process/build_manifest.py
```

Cuối phiên (AGENTS.md):

- cập nhật STATE, FINDINGS, DECISIONS, ISSUES;
- chạy G0;
- commit và push lên `hmm-core-localization`.

## 6. Khi gặp sự cố

| Sự cố | Làm gì |
|---|---|
| Job lỗi trên Kaggle | Đọc `jobs/*/research/logs/job.log` trong output; `oom_suspect` thì giảm làn hoặc ipar |
| Push bị từ chối | Bộ điều phối tự tránh tài khoản đó; kiểm trên web Kaggle |
| Số khác run cũ | So `git_commit` / `code_sha` và version dataset |
| Hết hạn mức GPU | Người dùng xem trên web Kaggle; dùng tài khoản GPU kế tiếp theo thứ tự ưu tiên |
| Container khởi động lại | Chạy lại `orchestrate.py` (resume); scratchpad có thể mất, khi đó cần token và feature bank lại (§1–2) |
