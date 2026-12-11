# PDF 2 — Engineering & Operations Lessons

**Đề tài:** HMM-Core Localization. **Đợt:** 27–29/11/2026. **Nhánh:** `hmm-core-localization` (bản sao `claude/nice-fermi-l7bzd6`).

**Nguồn chuẩn:**

- `research/reports/ENGINEERING_LESSONS.md` (quy tắc R1–R21);
- `research/ISSUES.md` (A01–A36);
- `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (bên trong một phiên L4 x4);
- `research/reports/CHIEN_LUOC_CHIA_VIEC.md` (giữa các phiên và tài khoản).

Tài liệu này tổng hợp kinh nghiệm, **không** thay các nguồn trên.

---

## 1. Môi trường thực tế đã dùng

| Thành phần | Thực tế (đo hoặc quan sát) | Ghi chú |
|---|---|---|
| Container điều phối (phiên Claude) | 4 vCPU, khoảng 16 GB RAM, **có thể bị khởi động lại bất cứ lúc nào** (A30) | Chỉ dùng để điều phối, merge, lập bảng, và job ≤ 2 phút có sẵn dữ liệu |
| Kaggle CPU commit session | 4 vCPU, khoảng 30 GB RAM, không internet | Không tốn hạn mức GPU |
| Kaggle T4 | 1 × T4 16 GB | Việc một tiến trình (k12 SeqVLAD), các notebook dump cũ |
| Kaggle L4 x4 | 4 × L4 (~22 GB dùng được), 48 vCPU, 189 GB RAM [V] | Cần `machine_shape: NvidiaL4` + `competition_sources: ["gemma-4-developer-agent"]` (người dùng xác nhận được phép) |
| Feature bank | khoảng 19 GB descriptor fp16; nguồn public: `vpr-descriptor-dumps`, `hmm-featbank-extra`, `hmm-featbank-v4` (v2), `hmm-seqvlad-frames`, `*-vpr-dump` | HMM chạy trên CPU từ dump, không cần ảnh |
| Tài khoản | GPU: 5 tài khoản (D13). CPU: mọi tài khoản đã cấp, theo thứ tự ưu tiên, dùng ít nhất có thể (D16) | Token chỉ ở scratchpad (`secrets/accounts.tsv`, chmod 600) |
| Tài nguyên đã tiêu | 11.8 GPU-giờ (đo từ log), 134 phiên CPU, 53.6 giờ CPU-phiên | `handoff/Process/RESOURCE_LEDGER.md` |

## 2. Bài học theo nhóm: lỗi → hậu quả → cách sửa → quy tắc

### 2.1. Tính đúng của code và phương pháp

| Lỗi | Hậu quả | Sửa | Quy tắc |
|---|---|---|---|
| A22: lấy mẫu hard-negative không trọng số khi fit LLR | LLR lệch thấp; hàng H2–H4 của E01 vô hiệu | Trọng số Horvitz–Thompson | Mọi ước lượng từ mẫu có chọn lọc phải có trọng số bao gồm |
| A23, A26: sai đơn vị vị trí hoặc vận tốc (stride, mét so với arc-length) | Prior chuyển động sai ×stride; LV sụp | Đổi đơn vị trong loader; assert trên calibration | R1 |
| A25: lưới kernel cố định không phủ tốc độ 4Seasons | Baseline bị thiệt, kết quả cũ superseded | Lưới data-driven cho mọi phương pháp | R1: baseline được hưởng cùng thông tin |
| A21: contrast enhancement của SeqSLAM phá đỉnh trên bản đồ dày | SeqSLAM thấp giả tạo | Tune L và enhancement trên calibration | Baseline phải được tune như phương pháp đề xuất |
| A33: dùng chung 322 px cho mọi model | NetVLAD/CosPlace thấp hơn công bố 4–7 điểm (F24) | Trích lại ở độ phân giải gốc; kết luận giữ nguyên (F27) | Input chính thức của repo gốc cho từng model; self-check (R2) |
| A34: so baseline causal với số công bố offline | So sánh không công bằng | Bảng online và offline tách riêng (F28) | Luôn ghi rõ causal hay centred |
| A32 / A32b: không có fallback suy biến | HMM thua ảnh đơn ở MSLS-sf DINOv2 | leak = 1 + β = 1 bằng posterior ảnh đơn; áp dụng đồng loạt | R13; ghi rõ là test-informed |
| I30 (R11, R12): tham số ở biên lưới; hình học bị temper bởi β | Trọng số sai thang | Cờ biên lưới, mở rộng một lần; w/β không temper | R11, R12 |
| A35: kích thước giải mã tính theo unit; "FP32" trên L4 thực ra là TF32 | Kết quả có thể phụ thuộc cách chia việc; precision không như khai báo | Một kích thước mỗi part; FP32 thật mặc định, BF16/TF32 qua cổng kiểm | R18, R19 |
| **Bài học chung** | — | Test vét cạn `tests/test_hmm_core.py` (G0) bắt mọi lỗi bảo toàn khối lượng; mọi tối ưu có test chứng minh kết quả không đổi | — |

### 2.2. Dữ liệu và feature bank

- Tái sử dụng dump có sẵn trước khi trích lại (D01): tiết kiệm khoảng 6–8 GPU-giờ.
- **Căn hàng bằng meta:** dump mới phải lấy danh sách ảnh từ meta của dump cũ (`build_extract.py`). Kiểm meta và R@1 ảnh đơn sau khi tải (như A33).
- **Chia sẻ giữa tài khoản:** tài khoản B không mount được output kernel riêng tư của A. Dùng dataset public hoặc kernel public (D16).
    - `hmm-featbank-v4` v2 (341 file) đã gỡ ghim mọi job.
    - Kiểm chứng: job SALAD-Nordland và JIST-RobotCar chạy chỉ từ dataset public cho kết quả giống hệt run cũ.
- **Upload:** dùng hardlink, không symlink (R6). Kiểm số file sau upload, có phân trang. Payload lớn hơn khoảng 1 MB đưa vào dataset (R5).
- **Nhiều nguồn cùng cấp một thư mục feature bank:** runner phải **hợp nhất theo từng file**. Trước 29/11 runner chỉ lấy nguồn đầu tiên nên job có thể thiếu descriptor; đã sửa.

### 2.3. GPU

| Bài học | Số đo / bằng chứng | Quy tắc |
|---|---|---|
| Xin L4 mà thiếu grant thì âm thầm nhận T4 | k07 [V] | Cell đầu in "requested vs actual" |
| Gắn dataset khổng lồ làm khởi động chậm | k09: khoảng 17 phút trước khi code chạy [V] | Chỉ gắn dataset cần (R10) |
| Smoke trên T4 kẹt hàng đợi | hơn 25 phút; L4 được cấp sau khoảng 4 phút [V] | Smoke trên phần cứng đích (R9) |
| 4 tiến trình độc lập + hàng đợi LPT tận dụng được 4 GPU | k11: 143.5 T4-phút trong 9.98 phút (14.4×); k09: 10.3× [V] | Không DDP/DataParallel cho suy luận |
| GPU chỉ bận 72–84 % khi có phần CPU (RANSAC/PnP) | k11/k09 [V] | WPG = 3 cho việc có phần CPU |
| Đổi độ phân giải mà giữ batch thì OOM | 5/8 kernel T4 (R16) | Dò batch tự động theo phần VRAM của worker; OOM thì chia đôi batch |
| Giải mã một lần, mọi model dùng chung; một lần chép lên GPU; một resize mỗi kích thước; đệm batch cuối; bộ đệm kết quả trên GPU | Test CPU: kết quả không đổi [S] | `CHIEN_LUOC_TOI_UU_GPU_L4x4.md` T5–T6 |
| **Chưa đo trên L4:** img/s từng model, batch được chọn, WPG 1 so với 2 | — | Phiên smoke L4 đầu tiên (PDF 3) |

### 2.4. CPU và phân phối việc

| Bài học | Số đo | Quy tắc |
|---|---|---|
| Container khởi động lại giết job cục bộ | A30 | Job trên 10 phút chạy trên Kaggle CPU (R4) |
| Hai job Boreas trong một phiên 30 GB bị OOM | R15 | Job nặng chạy một mình; mô hình RAM học từ số đo |
| Luồng BLAS không làm nhanh job HMM | 203 s → 199.5 s (1 → 4 luồng) [V] | Song song bằng tiến trình |
| **Song song trong job, chính xác từng bit:** dò lưới calibration bằng pool fork, chọn theo thứ tự cũ | E18 4s3: 203 s → 64.7 s (3.1×), `metrics.json` giống hệt [V] | `HMMLOC_PAR`; làn × ipar = 4 vCPU (R20) |
| Cách chia cũ (2 job/phiên, round-robin, đẩy hết một lúc) lãng phí | Mô phỏng E18 + E37: 122 phiên, khoảng 120 phút, so với 39 phiên, 65.5 phút trên **4 tài khoản** [S] | `research/sched/plan.py` + `orchestrate.py` (D15, D16) |
| Phiên thường chiếm slot của tài khoản chủ dữ liệu bị ghim | 65 → 82 phút trong mô phỏng | Để dành slot của tài khoản chủ; tốt nhất là gỡ ghim |
| Provenance: run trên Kaggle ghi `nogit` | 195 run (A36) | Runner ghi commit lúc build + mã băm code; merge ghi vào run (R21) |

### 2.5. Tự động hoá và giám sát

- **Một monitor/bộ điều phối duy nhất:**
    - poll thưa và thích nghi; ngân sách ≤ 30 lệnh status mỗi phút;
    - đánh dấu `.merged` để merge idempotent (R14);
    - state ghi nguyên tử, nên chạy lại được sau khi container khởi động lại.
- `KAG_TIMEOUT` dài cho upload và tải (R7). Output của kernel lỗi không mount được (R8).
- Không chờ bằng `pgrep -f` khớp chính dòng lệnh của nó (R17).
- Kaggle đổi `_` thành `-` trong slug kernel. Mọi slug chỉ dùng `-`.
- Kaggle CLI không có lệnh huỷ kernel: muốn dừng phải đẩy bản no-op hoặc xoá kernel. Vì vậy smoke phải ngắn.

### 2.6. Bảo mật

- Token chỉ trong `$SP/secrets/accounts.tsv` (chmod 600), đọc qua `kag.sh`. Không in, không commit, không ghi log.
- Email và thông tin cá nhân của người dùng không đưa vào request ngoài.
- Dataset public chỉ chứa descriptor dẫn xuất. Giấy phép dataset gốc ghi ở `research/DATASETS.md` (Brisbane: CC BY-NC-SA).

### 2.7. Tài liệu và bằng chứng

- Mọi bảng sinh từ registry bằng script (`make_*_table.py`, `make_all_results.py`). Không gõ tay số.
- Code mẫu trong tài liệu chiến lược được **trích tự động từ code thật** (`research/reports/l4x4_strategy/build_doc.py`), nên tài liệu không lệch code.
- md → PDF (`automation/md2pdf_chrome.py`): danh sách cần dòng trống phía trước, và danh sách lồng cần thụt 4 dấu cách. Nếu không, PDF dính chữ.

## 3. Công cụ đã xây (đều có test)

| Công cụ | Vai trò | Test |
|---|---|---|
| `hmmloc/` + `tests/test_hmm_core.py` | Lõi HMM, các thí nghiệm E01–E37 | G0 (vét cạn) |
| `hmmloc/exp/par.py` | Song song chính xác trong job | So từng bit (E18 / E37) |
| `kaggle/cpu/build_cpu.py` | Kernel CPU: làn × ipar, LPT, đo RAM, ghi commit, hợp nhất nguồn | E2E giả lập `/kaggle`, so với registry |
| `research/merge_remote_runs.py` | Merge idempotent, ghi commit lúc build | Chạy lại 2 lần |
| `research/sched/` | Mô hình chi phí, lập kế hoạch, điều phối, chính sách tài khoản | `test_sched.py` (ràng buộc, ngắt giữa chừng rồi chạy tiếp, thử lại, phụ thuộc, ưu tiên) |
| `kaggle/l4x4/` | Runner đa GPU (k11, k09, extract) | `test_runner_local.py`, `test_extract_local.py` |
| `automation/md2pdf_chrome.py` | Xuất PDF | — |

## 4. Liên kết findings

| Bài học kỹ thuật | Finding liên quan |
|---|---|
| A33 (độ phân giải gốc) | F24, F27 |
| A34 (centred) | F28 |
| A32b (fallback) | N7, N8 trong PDF 1 |
| A22 (LLR) | H2–H4 của E01 vô hiệu |
| A25, A26 | F15, F16 (bảng chính chạy lại) |
