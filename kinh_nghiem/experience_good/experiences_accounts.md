# Cách làm hay — Tài khoản: chia acc, quota, quyền cuộc thi, ẩn danh, token

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 12 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (9 mục)

### HMMREF-Q11 — Xử lý token Kaggle
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §3 "Token"
- **Cách làm:** Người dùng cung cấp `secrets/accounts.tsv` (`username<TAB>KAGGLE_API_TOKEN`) đặt trong scratchpad, chmod 600. Gọi Kaggle qua wrapper `research/handoff_v4/tools/kag.sh` (cần env `SP`).
- **Quy tắc:** Không bao giờ commit, in ra hay ghi log token.

### HMMREF-Q12 — GPU chỉ dùng 5 tài khoản theo thứ tự ưu tiên; L4×4 cần grant cuộc thi
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §3 "GPU" (D13, D16)
- **Cách làm:** GPU chỉ trên 5 tài khoản, thứ tự ưu tiên acc21, acc30, acc11, acc25, acc22. Kernel GPU được phép public (`kaggle/l4x4/build.py --public`). L4×4: `machine_shape: NvidiaL4` + `competition_sources: ["gemma-4-developer-agent"]` (người dùng xác nhận được phép, 28/11). T4 chỉ dùng cho việc một tiến trình (k12 SeqVLAD).
- **Quy tắc:** Chỉ dùng tài khoản GPU đã được cấp, theo thứ tự ưu tiên đã thống nhất.
- Xem thêm: QL-A18

### HMMREF-Q14 — Phiên CPU: dùng ít tài khoản và phiên nhất đạt makespan trong 5% tốt nhất
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §3 "CPU (D16)"
- **Cách làm:** Được dùng phiên CPU của mọi tài khoản đã cấp (19 hiện có; người dùng có 30, cấp thêm khi cần, hỏi trước), tối đa 5 phiên mỗi tài khoản, ưu tiên acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại. Chỉ dùng ít tài khoản và phiên nhất đạt makespan trong 5% so với tốt nhất (`research/sched/accounts.py`, `plan.py`).
- **Quy tắc:** Hỏi trước khi cần thêm tài khoản; tối thiểu hoá số tài khoản/phiên dùng.

### HMMREF-SEC — Token chỉ nằm trong scratchpad của phiên
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` §Bảo mật · 27/11/2026
- **Cách làm:** Token Kaggle chỉ nằm trong scratchpad của phiên (quyền 600), không commit, không in ra log.
- **Quy tắc:** Token sống ngoài repo, quyền 600, không bao giờ xuất hiện trong log.

### QL-A19 — Kiểm quyền L4 theo tài khoản trước khi xếp job tầng cao
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A19 · 08/12/2026
- **Cách làm:** Quyền L4 = đã tham gia cuộc thi `gemma-4-developer-agent` (`userHasEntered`; chấp nhận luật chỉ làm được trên web) và còn quota GPU tuần; hạn chót cuộc thi (02/12) đã qua nhưng grant vẫn hoạt động. `competitions list -s … -v` trên 30 tài khoản: 29/30 đã tham gia cả 2 cuộc thi (L4, RTX), chỉ `acc27` chưa tham gia cuộc thi L4. Probe 02:54 UTC (`NvidiaL4` + grant): `acc12`, `acc02` nhận 4× NVIDIA L4; `acc21`, `acc11` bị từ chối "Maximum weekly GPU quota of 30.00 hours reached" (L4/RTX vẫn trừ quota GPU tuần); `acc29`, `acc16` đã tham gia nhưng ledger HMM ghi 10/10 lần L4 ra NO_GPU (chỉ T4).
- **Quy tắc:** Trước khi xếp job vào tầng L4/RTX: kiểm `userHasEntered` cho cuộc thi của tầng và quota > 0. Lỗi quota là điều kiện tài khoản, không phải một lần thử.

### QL-CHK-8 — Không commit token
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 8
- **Cách làm:** `grep -r KGAT experiments/` phải rỗng trước khi đẩy/commit.
- **Quy tắc:** Chạy grep token trước mỗi commit.

### QL-CHK-11 — Job GPU > 1 h: quota tài khoản phải giảm
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 11
- **Cách làm:** Job GPU chạy > 1 h thì quota GPU của tài khoản phải giảm (A14). Thời gian chạy vượt 2× ước tính thì điều tra ngay.
- **Quy tắc:** Xác nhận tài nguyên đang được dùng thật bằng quota, không tin trạng thái RUNNING.
- Xem thêm: QL-A14

### VQ-8 — Token chỉ truyền qua biến môi trường từng lệnh
- **Nguồn:** `handoff/HANDOFF_WORK.md` đầu file, §2 mục 5, §4.3 · 10/12/2026
- **Cách làm:** Token Kaggle chỉ được chủ dự án dán trong chat; khi chạy thì truyền qua biến môi trường cho từng lệnh (`KAGGLE_API_TOKEN`, hoặc `KG_<account>` cho `launch.py`). Kaggle CLI 2.x nhận token dạng KGAT_ qua env. Vì token đã dán dạng chữ trong chat, đã khuyên chủ dự án tạo lại token.
- **Quy tắc:** Không bao giờ ghi token ra file, repo hay memory; token lộ trong chat thì đề nghị tạo lại.

### VQ-9 — Cảnh báo rủi ro khi một người điều khiển nhiều tài khoản Kaggle
- **Nguồn:** `handoff/HANDOFF_WORK.md` §2 mục 4 · 10/12/2026
- **Cách làm:** Các tài khoản khác là của teammates đã đồng ý cho chủ dự án chạy; khi chủ dự án muốn chạy A, B, C song song trên các tài khoản đó, đã nhắc rủi ro Kaggle khoá tài khoản nếu phát hiện một người điều khiển nhiều tài khoản. Bảng phân bổ tài khoản trong handoff chỉ ghi tên, không token.
- **Quy tắc:** Ghi rõ sự đồng ý của chủ tài khoản và nêu rủi ro chính sách trước khi dùng nhiều tài khoản; tài liệu phân bổ chỉ chứa tên.

## Kế thừa từ HMM-Develop — vận hành (3 mục)

### HMM-GAP-7 — (HMM→qlab) Ledger mỗi lần thử, sổ tài nguyên, mô hình chi phí học từ số đo
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 7 (L34, L90, L43, L8); `README.md` bảng ưu tiên (2026-12-08)
- **Cách làm:** Dùng ledger để quản lý quota 30 h/tuần, đo tỉ lệ stuck theo tầng (B6), và làm `est_h` đúng hơn (A20).
- **Quy tắc:** Ghi ledger ở mọi nhánh kết thúc, sinh sổ tài nguyên và `observed.jsonl`. Trạng thái qlab (README 2026-12-08): **MỘT PHẦN** (mới có `events.log`).

### HMM-OPS-80 — (HMM) Bảo mật token Kaggle
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L80; `handoff/Process/OPERATING_GUIDE.md` §Token
- **Cách làm:** Token chỉ ở `$SP/secrets/accounts.tsv` (chmod 600), đọc qua wrapper; không in, commit hay log; quét `KGAT_` trước mỗi commit.
- **Quy tắc:** qlab: ĐÃ CÓ (`QLAB_ACCOUNTS` ngoài repo; checklist `grep -r KGAT`); thêm pre-commit hook hoặc bước trong `release.py`: `git grep -nE 'KGAT_[A-Za-z0-9]{6}'` phải rỗng.

### HMM-OPS-90 — (HMM) Sổ tài nguyên dựng tự động từ log
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L90; `handoff/Process/build_ledger.py`, `RESOURCE_LEDGER.md`
- **Cách làm:** Theo kernel ghi account, start, wall, số GPU, GPU-giờ, task.
- **Quy tắc:** qlab: GAP rẻ — từ `gpu_ledger.jsonl` sinh `experiments/RESOURCE_LEDGER.md` (GPU-giờ theo tài khoản, tầng, họ job) để quản lý quota.
