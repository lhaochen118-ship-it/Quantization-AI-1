# PDF 2 — Engineering & Operations Lessons (bàn giao v6)

**Đề tài:** HMM-Core Localization. **Đợt:** 27/11 – 02/12/2026 (v6 thêm §7: 01–02/12, A64–A72). **Nhánh:** `hmm-core-localization`.
**Bản trước:** `handoff/archive_2026-11-29/PDF2_Engineering_Operations_Lessons.md` (mục 2.1–2.7 của bản đó vẫn đúng, tóm tắt lại ở §2).

**Nguồn chuẩn:**

- `research/ISSUES.md` (A01–A72);
- `research/reports/ENGINEERING_LESSONS.md` (R1–R21);
- `research/reports/CHIEN_LUOC_CHIA_VIEC.md`;
- `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`.

Tài liệu này tổng hợp kinh nghiệm, không thay các nguồn trên.

---

## 1. Môi trường và tài nguyên thực tế

| Thành phần | Thực tế | Ghi chú |
|---|---|---|
| Container điều phối | 4 vCPU, ~16 GB RAM, có thể khởi động lại bất cứ lúc nào (A30); **clone nông** (A47) | Chạy `git fetch --unshallow` trước mọi việc truy vết; `pip install -r requirements.txt` (A40) |
| Kaggle CPU | 4 vCPU, ~30 GB RAM, không internet | Mọi job HMM > 2 phút |
| Kaggle L4 x4 | 4 × L4 (~22 GB), 48 vCPU, 189 GB RAM | `machine_shape: NvidiaL4` + `competition_sources` |
| Feature bank | ~19 GB descriptor fp16, dataset public | `handoff/Process/fetch_feature_bank.py` |
| Ảnh Oxford cho hình học | `creatorofuniverses/oxfordrobotcar-iprofi-hack-23`, `pnvlad_oxford_robotcar/<track>/images_small/stereo_centre/` | A58: câu "không có ảnh Oxford" trước đây là sai |

**Tài nguyên đã tiêu 30/11** (chi tiết `handoff/Process/RESOURCE_LEDGER.md` §30/11):

| Đợt | Tài khoản | Phiên | Job | Wall | Phiên-phút |
|---|---|---|---|---|---|
| W0 canary | acc21 | 5 CPU | 5 | 74 phút | 164 |
| W1 (PROTOCOL v2) | acc30, acc26, acc24, acc18, acc01 | 75 CPU | 231 | 147 phút | 3 049 |
| W2 hình học 4Seasons | acc25 | 1 L4x4 | k09, 79 692 cặp | 16.8 phút | 1.12 L4-GPU-giờ |
| W3 (PROTOCOL v3) | acc21, acc30, acc26, acc24, acc18, acc01 | 125 CPU | 161 | 153 phút (dự báo 157) | 3 101 |
| W4a + W4b | acc25 | 2 L4x4 | k09, 426 155 cặp | 55 phút | 3.67 L4-GPU-giờ |

Tổng 30/11: 205 phiên CPU (~105 phiên-giờ), ~4.8 L4-GPU-giờ, **0 phiên lỗi** trong W1/W3. Cả 7 tài khoản được cấp đều đã dùng; không cần thêm tài khoản.

## 2. Bài học cũ (27–29/11) vẫn áp dụng

- **Tính đúng:**
    - LLR từ mẫu chọn lọc cần trọng số Horvitz–Thompson (A22).
    - Đơn vị vị trí/vận tốc phải assert trên calibration (A23, A26).
    - Baseline được hưởng cùng lưới và cùng tune (A21, A25).
    - Input chính thức cho từng model (A33).
    - Causal và centred báo riêng (A34).
    - Fallback suy biến leak = 1, β = 1 (A32b).
- **Dữ liệu:**
    - Tái dùng dump.
    - Căn hàng theo meta.
    - Dataset public để chia sẻ giữa tài khoản.
    - Upload bằng hardlink.
    - Runner hợp nhất nguồn theo từng file.
- **GPU:**
    - 4 tiến trình độc lập + hàng đợi LPT, không DDP.
    - Smoke trên phần cứng đích.
    - Chỉ gắn dataset cần.
    - Dò batch tự động.
    - FP32 thật, TF32 phải bật có chủ đích (A35).
- **CPU:**
    - Song song bằng tiến trình, không BLAS.
    - Song song trong job giữ kết quả giống hệt từng bit (`hmmloc/exp/par.py`).
    - Job nặng chạy một mình.
- **Vận hành:**
    - Một bộ điều phối duy nhất, state nguyên tử, merge idempotent.
    - Slug dùng `-`.
    - Kaggle không huỷ được kernel, nên smoke phải ngắn.
- **Bảo mật:** token chỉ ở `$SP/secrets/accounts.tsv` (chmod 600), gọi qua `kag.sh`. Không in, không commit, không log.

## 3. Bài học mới 30/11 – 01/12: lỗi → hậu quả → cách sửa → quy tắc

### 3.1. Registry, provenance và gộp kết quả

| Mã | Lỗi | Hậu quả | Sửa | Quy tắc |
|---|---|---|---|---|
| A37 | Bảng cũ lấy "dòng ok cuối" theo thứ tự file | có thể lấy nhầm run code cũ | `research/audit/current_view.py`; kiểm 0/307 ô sai | Chọn run hiện hành theo phiên bản code, không theo thứ tự merge |
| A47 | Clone nông (52/203 commit) | không thấy commit gây lỗi A24 | `git fetch --unshallow` | Bước đầu tiên của mọi phiên |
| A53 | `consolidate.sh` merge kernel vào registry chính, trong khi kernel build từ worktree đã có dòng của phiên trước | 6 009 dòng cho 236 run | `research/sched/waves/import_worktree.py`: nhập từ registry worktree, khoá (remote id, thời điểm, ô) | **Một đợt = một worktree; gộp bằng `consolidate.sh <wave>`**; kiểm số dòng + so từng byte |
| A54 | 4 giá trị v1 cũ không tái lập trên code mới | số cũ sai lệch | overlay `superseded`, đánh dấu [R] | Mỗi lần đổi code, chạy lại toàn bộ ô bằng một phiên bản (đã làm ở E52) |
| A48 | Kaggle và cục bộ lệch NLL ~1e-7 (BLAS float32) | "giống hệt từng bit" chỉ đúng trong một nền tảng | ghi rõ | So R@1 và lựa chọn chính xác; NLL so theo dung sai |

**Kiểm chứng đã làm ở W3:** 153 dòng nhập, 0 trùng, 459 file của 153 thư mục run khớp từng byte với output kernel, `git_commit` = 1c85ce2 cho cả 153 dòng.

### 3.2. Thống kê và phân tích

| Mã | Lỗi | Sửa | Quy tắc |
|---|---|---|---|
| A38 | CI bootstrap với 2–5 sequence test vô nghĩa | quy tắc few-cluster (khối 50 frame), báo kèm số sequence | Mọi bảng ghi số đơn vị test |
| A45 | `metrics.json` chỉ có tổng hợp, không đếm lại được | `Bench.evaluate` lưu thống kê theo khối | Lưu dữ liệu đủ để tính lại mọi kiểm định |
| A49 | ECE bỏ frame có confidence > 1 do làm tròn | clip [0, 1] | — |
| A55 | one-SE với SE theo cụm suy biến khi 1–3 sequence calibration | S3v3 dùng SE theo đơn vị | Kiểm quy tắc chọn trên trường hợp biên (1 sequence) bằng test |
| A56 | DL với SE = 0 cho trọng số vô hạn | SE sàn 1e-3 + trung bình không trọng số + đếm +/0/− | — |
| A62 | Protocol ghi sai ngày khoá; câu chữ cho phép hai cách đọc tập dev | đính chính; chấm cả hai cách | Viết quy tắc quyết định như **code** (`stats_e52.py`) trước khi chạy |
| A63 | Chạy script phân tích trên 148/153 ô để thử → H37 "đạt" giả | kết luận chỉ từ tập đầy đủ; báo công khai | **Thử script trên dữ liệu giả hoặc tập dev cũ, không trên dữ liệu đang chờ chấm** |

### 3.3. Phương pháp (lỗi do chính agent)

| Mã | Lỗi | Hậu quả | Sửa |
|---|---|---|---|
| A41 | So các họ có lưới kích thước khác nhau bằng min NLL in-sample | lạc quan theo kích thước lưới | cross-fit (E38) |
| A43 | Baseline hình học chấm trên tập ứng viên hợp (có ứng viên do HMM tìm) | so sánh không công bằng | giao thức cùng ngân sách S5 / H5 |
| A46 | v1 chọn ở biên lưới cho LV (vstd 1.0 ở 100/131 ô) | LV bị thiệt | lưới mở rộng (E38) |
| A50 | Bước 1 (τ, ME, lưới vận tốc) fit trên toàn calibration, không cross-fit | lạc quan nhẹ | ghi nhận giới hạn |
| A51 | Fold theo `unit % 5` cắt cùng một traversal vào train và held-out | S2/S3 sai khi < 10 sequence | fold theo nhóm sequence (ea972ab) |
| A52 | Cache kernel theo `id(ep)` có thể bị dùng lại sau khi giải phóng | E48 crash (E38 không bị ảnh hưởng) | memo gắn vào đối tượng kernel |
| A60 | Ứng viên hình học sinh từ cấu hình HMM khác nhánh H5 | độ phủ 33–77 % | ứng viên = top-10 ảnh đơn ∪ top-10 HMM ngoại quan |

**Rà soát độc lập trước khi chạy hết** (D19, user yêu cầu) đã bắt được A49–A51 khi W1 mới chạy 26/75 phiên. Đợt được dừng 18 phút, sửa, rồi chạy tiếp. Rà soát trước W3 bắt được thang HUB sai, AR tốn bộ nhớ, vel K=1 và OOF chưa lưu. Đây là thói quen nên giữ.

### 3.4. Lập lịch và chia việc (`research/sched/`)

| Mã | Bài học | Số đo | Quy tắc |
|---|---|---|---|
| A57 | Mô hình chi phí trộn wall của run song song (ipar) với số đo nối tiếp, nên đánh giá thấp ~2× | W1: Boreas dự báo 97 phút, chạy 132–146; makespan 101 so với 129 | Ưu tiên số đo có ipar (`observed.jsonl`); bộ nhớ theo (tag, base); kiểm lại: W3 dự báo 157, chạy 153 |
| — | Job Boreas là đường găng của mọi đợt | ~150 phút với ipar 4 | Đẩy Boreas lên đầu (LPT) — đã có; giảm thêm cần chia Boreas theo traversal |
| — | D16 "ít tài khoản nhất trong 5 % makespan" | W3: 6 tài khoản đủ; thêm tài khoản không rút được đường găng | Dùng `plan.py` để chọn số tài khoản |
| A59 | Script viết cho chạy cục bộ ghi output ngoài thư mục job, nuốt lỗi (rc 0) | 8 ô E41 hỏng âm thầm | mọi script trên Kaggle tạo thư mục output và `exit 1` khi lỗi |

### 3.5. GPU L4x4 (W2, W4)

| Mã | Lỗi / bài học | Số đo | Quy tắc |
|---|---|---|---|
| A61a | Cache đặc trưng GPU theo worker tính 2.3 MB/ảnh; thực tế ~3.3 MB + phân mảnh | Oxford (nhiều ảnh khác nhau) đầy VRAM sau ~19 phút | cap 30 % VRAM / 3.5 MB, ghi đè được |
| A61b | OOM bị coi như unit hỏng (2 lần thử → failed) | 291 unit cháy trong ~30 s; W4a dừng sớm | OOM: xoá cache, giảm cap một nửa, thử lại tối đa 6 lần |
| — | Chạy lại phần còn thiếu bằng chunk mới (v3b) | W4b 22 phút, 0 OOM, không đo lại cặp cũ | `make_pairs3.py` bỏ cặp đã đo; tên chunk mới cho lần chạy bù |
| — | Một phiên L4x4 đủ cho hình học của cả 6 dataset × 2 descriptor | 426 nghìn cặp, 55 phút | GPU không nằm trên đường găng; đừng dàn trải GPU |

### 3.6. Code tối ưu nhưng không đổi kết quả

- `hmm.forward` viết lại cho K=1, dùng `csr_matvec` trực tiếp, leak tại chỗ, bỏ nhân ×1.0, tuỳ chọn `need_vel`.
    - Nhanh hơn 1.2–1.9×.
    - **Giống hệt từng bit:** `tests/_forward_ref.py` giữ bản cũ nguyên văn; `tests/test_forward_bitwise.py` so 2 304 cấu hình ngẫu nhiên + đường thật.
- `emission.ar_whiten_`: tại chỗ, theo khối từ cuối, sd theo khối, không lan truyền NaN.
    - So với vòng lặp ngây thơ: `tests/test_e52.py`.
- Song song trong job (`par.py`) giữ thứ tự chọn, nên kết quả không phụ thuộc số worker.
- **Quy tắc:** mọi tối ưu có test chứng minh kết quả không đổi, viết trước khi chạy đợt.

## 4. Quy trình một đợt (đã chạy 3 lần không lỗi)

1. Viết code và test (G0 + test riêng), rà soát độc lập.
2. Khoá PROTOCOL (`research/PROTOCOL.md`) và quy tắc quyết định dạng code (`research/audit/stats_*.py`). Commit, push.
3. Sinh danh sách job (`research/sched/waves/w*_jobs.py`) → `plan.py` (chọn số tài khoản theo D16) → tạo worktree `$SP/wt_<wave>` ở commit khoá.
4. `orchestrate.py --wave <w>` (có thể chạy lại sau khi container khởi động lại).
5. Chờ bằng watcher có timeout dài; không poll dày.
6. `consolidate.sh <wave>` → kiểm số dòng, trùng ô, `git_commit`, so từng byte.
7. Chạy script quyết định **một lần** trên tập đầy đủ → FINDINGS, HYPOTHESES, DECISIONS, ISSUES, STATE → commit, push.

## 5. Công cụ (đều có test)

| Công cụ | Vai trò | Test |
|---|---|---|
| `hmmloc/` | Lõi HMM, emission (AR, HUB), selector v3 | `tests/test_hmm_core.py` (G0), `test_forward_bitwise.py`, `test_e52.py` |
| `hmmloc/exp/e38_selector.py`, `e52_v3.py` | Selector v2/v3 + benchmark | `test_e52.py`, replica S1 = W1 trên 51/51 ô |
| `hmmloc/exp/e44_geoprop.py` | Hình học công bằng, VoI, tiêm | so với E44 v1 |
| `research/sched/` | Chi phí, kế hoạch, điều phối, tài khoản | `test_sched.py` |
| `research/sched/waves/{consolidate.sh, import_worktree.py, import_local.py}` | Gộp đợt | kiểm số dòng + so byte |
| `research/audit/` | `current_view`, `reselect_e38`, `stats_w1`, `stats_e52`, `family_contrasts`, `h27_regime`, `e44_summary` | chạy lại cho cùng output |
| `research/k09v3/make_pairs3.py` | Cặp hình học, bỏ cặp đã đo | — |
| `kaggle/l4x4/` | Runner đa GPU (k09, k11, extract), xử lý OOM | `test_runner_local.py`, `test_extract_local.py` |
| `automation/md2pdf_chrome.py` | md → PDF (Unicode) | — |

## 6. Những gì nên làm khác đi (tự đánh giá)

1. **Khoá tiêu chí trước, kể cả cho phân tích hình học.** Claim VoI F33 được đưa ra khi độ phủ chưa đủ; sau đó phải thu hẹp.
2. **Đừng chạy script chấm điểm trên dữ liệu đang chờ** (A63). Thử trên dữ liệu giả.
3. **Viết quy tắc khoá dưới dạng code ngay khi khoá protocol.** Câu chữ tự nhiên dễ mơ hồ (A62).
4. **Ước lượng chi phí phải đến từ số đo cùng cấu hình song song** (A57).
5. **Mỗi script chạy trên Kaggle phải fail to, không im lặng** (A59).
6. **Giới hạn bộ nhớ GPU phải đo trên dataset có nhiều ảnh khác nhau nhất** (A61), không trên dataset nhỏ.

## 7. Bài học mới 01–02/12 (bàn giao v6): lỗi → hậu quả → cách sửa → quy tắc

Chi tiết từng mục: `research/ISSUES.md` A64–A72.

| Mã | Lỗi | Hậu quả | Cách sửa | Quy tắc rút ra |
|---|---|---|---|---|
| A65 | API Kaggle không có lệnh chấp nhận luật competition; L4x4 phụ thuộc competition `gemma-4-developer-agent` (hạn 02/12 23:59) | — | kiểm tra `userHasEntered` chỉ đọc | **Sau 02/12 có thể mất L4** → dùng T4 hoặc CPU; không gọi endpoint web nội bộ |
| A66 | `hmm.forward_backward_lag` cũ bỏ qua leak trong bước lùi, chỉ K = 1 | số pilot P8 chỉ xấp xỉ | E53 dùng `hmmloc/smooth.py` (làm mịn chính xác, có test dense) | thuật toán mới phải có bản tham chiếu dense trong test |
| A67 | chat cũ bị xoá, mất token / feature bank / npz trong container | blockstats E52 chỉ còn trên Kaggle | E53 tự dựng lại từ metrics.json đã commit | mọi thứ cần giữ phải được push hoặc lưu trong dataset Kaggle |
| A68 | so sánh float tuyệt đối nhiệt độ HUB; `np.logspace` lệch 1 ulp trên CPU AMD (VM L4) | 1 ô W6a lỗi | dung sai tương đối 1e-12 | không so float bằng `==` giữa các máy |
| A69 | agent phụ nhìn split test Oxford khi viết B14 | rủi ro rò rỉ | xác nhận lại chỉ trên calibration, ghi rõ | **agent phụ cũng phải tuân PROTOCOL**; cho agent dữ liệu calibration riêng |
| A70 | 6 bộ điều phối thăm dò cùng lúc → Kaggle giới hạn theo IP; bộ đọc trạng thái hiểu chữ "error" thành kernel lỗi | 9 phiên bị đẩy lại (trùng) | chỉ đọc regex `has status "KernelWorkerStatus.X"`; cổng API dùng chung (`.kaggle_gate`, ≥ 1,5 s, nghỉ 90 s chung); hoàn thành dự phòng qua `cpu_manifest.json`; xoá bản trùng | **không suy trạng thái từ từ khoá**; một cổng tốc độ cho mọi tiến trình dùng chung IP |
| A71 | `run.py` nhúng cả registry (3,2 MB) → > ~1 MiB | 400 SaveKernel mọi tài khoản | gửi registry rỗng (`build_cpu.py`) | Kaggle giới hạn script ~1 MiB; kernel chỉ ghi dòng mới, gộp ở máy chủ |
| A72 | E56 tính `Q·Rᵀ` theo khúc; tích float32 lệch bit theo hình dạng ma trận | 6/20 ô dừng ở tự kiểm FAMCHECK | tính một lần mỗi episode rồi cắt | **kết quả phải bất biến bit theo cách chia khúc**: tính trước rồi cắt |

**Mẫu chạy thử cục bộ không ghi registry chung.** Chạy một script thí nghiệm để thử phải đổi `hmmloc.exp.common.ROOT` / `REG`
sang thư mục tạm trước khi import thí nghiệm (mẫu: `$SP/e54_local/run_redirect.py`, ý tưởng 6 dòng: `import hmmloc.exp.common
as c; c.REG = tmp/'runs.jsonl'; c.ROOT = tmp; runpy.run_module('hmmloc.exp.e54_t3', run_name='__main__')`). Nếu không, dòng thử
lẫn vào `research/registry/runs.jsonl` và làm sai thống kê.

**Quy trình một đợt (v6, đã chạy W6–W14 không mất kết quả):** viết job list `research/sched/waves/jobs_wN.py` → `plan.py
--eps 0 --l4` → một worktree mỗi đợt ở scratchpad → `orchestrate.py` (cổng API dùng chung) → `consolidate.sh <wN>` (=
`import_worktree.py` + `merge_remote_runs.py`) → script thống kê trong `research/audit/` → báo cáo `research/reports/`.

**Tự đánh giá thêm:** (7) chạy nhiều đợt song song chỉ nhanh hơn khi API không bị giới hạn — 4 bộ điều phối là đủ; (8) mỗi
giả thuyết mới nên có quy tắc quyết định viết sẵn (như `VONG_TU_DONG_01_12.md` §4) trước khi đọc kết quả pilot; (9) dữ liệu
chưa dùng là tài nguyên khan hiếm: Oxford đã hết (43/43), mỗi kiểm định đăng ký trước tiếp theo cần dataset mới.
