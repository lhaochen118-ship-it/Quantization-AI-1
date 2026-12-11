# 07 — Hạ tầng, tài nguyên, quy tắc bắt buộc

## 1. Code (nguồn sự thật: `hmmloc/`)
| Đường dẫn | Nội dung |
|---|---|
| `hmmloc/hmm.py` | forward (có null, vận tốc, leak); `forward_backward_lag` |
| `hmmloc/emission.py` | softmax-τ, `LogisticLLR`, `fit_llr_multi` (Horvitz–Thompson) |
| `hmmloc/motion.py` | kernel, vận tốc ẩn, ME |
| `hmmloc/infoaware.py` | β_t (IA) |
| `hmmloc/baselines.py` | SeqSLAM causal và centred |
| `hmmloc/metrics.py` | R@1, NLL, ECE, CW, AUROC, bootstrap theo sequence |
| `hmmloc/data.py` | loader cho mọi dataset; `FB` = thư mục feature bank (env `HMMLOC_FB`); `DUMP_OF` ánh xạ tên descriptor (`netvlad_nat`, `cosplace_nat`, `seqvlad`, …) |
| `hmmloc/exp/` | các thí nghiệm E01–E37 (xem 04); `bench.py` là khung chung (calib/test, lưới, `Bench.run(leak=…)`) |
| `tests/test_hmm_core.py` | **Gate G0, chạy trước mọi thí nghiệm** (vét cạn đường đi M=3, K=2, T=4; bảo toàn khối lượng) |
| `kaggle/` | template kernel GPU k01–k14; `build_a33.py`; `cpu/build_cpu.py` (runner CPU); `l4x4/` (runner đa GPU) |
| `research/` | registry, runs, FINDINGS, ISSUES, DECISIONS, HYPOTHESES, PROTOCOL, THEORY, NOVELTY, DATASETS, MASTER_PLAN, STATE, reports |
| `nb_src/`, `nb2_src/`, `diag_src/` | notebook cũ, giữ nguyên để audit; **không sửa** |

## 2. Feature bank (descriptor đã cache; HMM chạy CPU trên đó)
Đặt `export HMMLOC_FB=<thư mục>`. Mỗi thư mục con có dạng `<tên>/dump/<descriptor>/<tag>.npy` + `<tên>/dump/meta/*.npz`.

| Thư mục FB | Nguồn trên Kaggle | Ghi chú |
|---|---|---|
| `dive-vpr-nb15a..d-dump`, `dive-vpr-nb16a/b-msls` | output kernel của acc21 + dataset `acc21/vpr-descriptor-dumps` | Nordland, RobotCar, CMU, MSLS × 6 descriptor (322 px) |
| `hmm-k01-nordseg`, `hmm-k02-4s-stopgo`, `hmm-k03-4s-scene2`, `hmm-k04-4s-scene3` | output kernel của acc21 (một phần cũng có trong `acc21/hmm-featbank-extra`) | |
| `hmm-k07-jist`, `hmm-k08-jist4s` | output kernel của acc21 | |
| `hmm-k12-seqvlad` | dataset `acc21/hmm-seqvlad-frames` (seqvlad); `seqvlad_raw` chỉ có trong output k12 (nhiều tài khoản) | 9.5 GB |
| `hmm-k13-newds` | output kernel `hmm-k13-newds` (T4: acc11 / acc30 / acc22) | QUT, Brisbane |
| `hmm-k14-kitti` | output kernel `hmm-k14-kitti` (acc30 / acc22) | KITTI |
| `*/dump/netvlad_nat`, `*/dump/cosplace_nat` | output kernel `hmm-a33-*` (acc21, acc25, acc30) | A33 native |
| `hmm-featbank-v4` **v2** (public, 341 file) | `acc21/hmm-featbank-v4` | native NetVLAD/CosPlace, k13, k14, SALAD (nb15a/b, nb16a/b), JIST (k07, k08): không job nào còn bị ghim |
| Boreas, NCLT, Oxford, St Lucia | dataset `acc21/{boreas,nclt,oxford-robotcar,stlucia}-vpr-dump` | loader `load_traversals` / `load_oxford` |

**Dataset gom (29/11, public): `acc21/hmm-featbank-v4`** (1.8 GB, 225 file). Chứa:
- `*/dump/{netvlad_nat,cosplace_nat}` + `meta` cho `dive-vpr-nb15c/d-dump`, `dive-vpr-nb16a/b-msls`, `hmm-k02/k03/k04-*`;
- toàn bộ dump của `hmm-k13-newds` và `hmm-k14-kitti`.

Layout trùng với thư mục FB, nên chỉ cần tải về rồi chép đè lên `$HMMLOC_FB`. Trên Kaggle CPU dùng nguồn `ds:acc21/hmm-featbank-v4=<tên FB>`.

## 3. Kaggle: tài khoản và runner

- **Token:**
    - Người dùng cung cấp file `secrets/accounts.tsv` (`username<TAB>KAGGLE_API_TOKEN`) đặt trong scratchpad, chmod 600.
    - **Không bao giờ** commit, in ra hay ghi log token. Wrapper: `research/handoff_v4/tools/kag.sh` (cần env `SP`).
- **GPU: chỉ 5 tài khoản** (D13), thứ tự ưu tiên (D16): acc21, acc30, acc11, acc25, acc22. Kernel GPU được phép public (`kaggle/l4x4/build.py --public`).
    - L4 x4: `machine_shape: NvidiaL4` + `competition_sources: ["gemma-4-developer-agent"]` (người dùng xác nhận được phép, 28/11).
    - T4 chỉ dùng cho việc một tiến trình (k12 SeqVLAD).
- **CPU (D16):** được dùng phiên CPU của **mọi tài khoản đã cấp** (19 hiện có; người dùng có 30, cấp thêm khi cần; hỏi trước khi cần thêm), tối đa 5 phiên mỗi tài khoản, theo thứ tự ưu tiên acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại. Chỉ dùng **ít tài khoản và phiên nhất** đạt makespan trong 5 % so với tốt nhất (`research/sched/accounts.py`, `plan.py`).
- **Chia việc đa tài khoản (chuẩn từ 29/11):** `research/sched/plan.py` → `research/sched/orchestrate.py`; chiến lược `research/reports/CHIEN_LUOC_CHIA_VIEC.md`. Cách cũ `dispatch_e18_wave.py` chỉ để tra cứu.
- **Runner CPU:** `kaggle/cpu/build_cpu.py <out> <acc/slug> <lanes> <sources> --jobs-json <file>` (hoặc job dạng chuỗi).
    - Nguồn có thể là `ds:owner/slug=fbname1+fbname2` hoặc `owner/kernel` (kernel public). Runner **hợp nhất** mọi nguồn theo từng file vào `fb/<tên>/dump/`.
    - Mỗi job: `ipar` tiến trình (`HMMLOC_PAR`); làn × ipar = 4 vCPU; job dài chạy trước; manifest ghi wall, RAM đỉnh, commit lúc build, mã băm code.
    - Chia việc hàng loạt: **`research/sched/plan.py` + `research/sched/orchestrate.py`** (thu và merge tự động). `dispatch_e18_wave.py` là cách cũ.
    - Thu về: `tools/collect.sh <acc> <slug>`, gọi `research/merge_remote_runs.py` (idempotent).
- **Runner L4x4:** `kaggle/l4x4/build.py <out> <owner/slug> l4 <run_id> [--smoke] [--wpg N] [--ds ...] [--payload-dataset owner/slug] TASK...`.
    - TASK là `k11:…`, `k09:…` hoặc `extract:<json từ build_extract.py>`.
    - Theo dõi bằng `kaggle/l4x4/monitor.py`.
    - **Chiến lược chuẩn để làm theo: `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`.** Lịch sử và số đo: `research/reports/HUONG_DAN_L4x4.md` (+ PDF "Hướng dẫn tận dụng GPU L4 x4"), §11–12.
- **Test runner:** `python3 kaggle/l4x4/test_runner_local.py`, `python3 kaggle/l4x4/test_extract_local.py`. Cả hai PASS ngày 28/11.

## 4. Quy tắc bắt buộc (tóm tắt; đầy đủ trong AGENTS.md, PROTOCOL.md, ENGINEERING_LESSONS.md R1–R17)

1. **Không tune trên test.** Mọi siêu tham số chọn trên calibration. Thay đổi thiết kế sau khi đã nhìn test phải ghi rõ trong ISSUES/DECISIONS và áp dụng **đồng loạt** cho mọi ô.
2. **Mọi số liệu phải có run_id** hoặc nguồn trích dẫn. Bảng được sinh bằng script, không gõ tay.
3. **Baseline được hưởng cùng thông tin** với phương pháp: lưới data-driven, đúng input chính thức, đúng giao thức (online với online, offline với offline).
4. **Tham số rơi vào biên lưới** thì gắn cờ, mở rộng lưới một lần, run cũ đánh dấu superseded.
5. **Job trên 10 phút không chạy cục bộ:** đẩy lên Kaggle CPU (container có thể khởi động lại).
6. **Job bộ nhớ lớn** (Boreas, MSLS-SeqVLAD): 1 job mỗi phiên CPU.
7. **GPU chỉ dùng cho trích xuất / hình học.** Smoke test trên phần cứng đích trước khi chạy dài. Khi đổi kích thước ảnh, batch tỉ lệ nghịch với số pixel.
8. **Upload dataset:** dùng hardlink (không symlink), kiểm tra size sau upload. Payload trên 1 MB đưa vào dataset.
9. **Cuối mỗi phiên:** cập nhật STATE, FINDINGS, DECISIONS, ISSUES; chạy `tests/test_hmm_core.py`; commit và push.
10. Git: nhánh chính của dự án là `hmm-core-localization` (đổi tên 29/11). `claude/nice-fermi-l7bzd6` là nhánh làm việc của phiên cũ, giữ làm bản sao. Phiên mới fetch `hmm-core-localization` để lấy toàn bộ lịch sử, và push lên nhánh mà người dùng hoặc hệ thống chỉ định.

## 5. Tài nguyên đã dùng (xấp xỉ, xem `reports/RUN_REPORT.md` cho chi tiết)

- **GPU T4:** khoảng 4.1 giờ cho k01–k08 trên acc21; thêm k12, k13, k14 và A33 trên nhiều tài khoản.
- **GPU L4 x4:** 2 phiên khoảng 10 phút (k11, k09) và 1 phiên A33 MSLS-cph (khoảng 11 phút).
- **CPU:** phần lớn E18/E37 chạy trên Kaggle CPU của 14 tài khoản; registry có 509 run.
