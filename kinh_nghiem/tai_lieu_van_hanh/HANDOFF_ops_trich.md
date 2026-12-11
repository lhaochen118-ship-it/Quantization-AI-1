# Trích phần VẬN HÀNH từ HANDOFF của repo cũ (V10–V16)

> **[kinh_nghiem]** Trích nguyên văn (đã ẩn danh) các mục hạ tầng/vận hành từ repo cũ `Quantization-AI-`, nhánh `17`:
> `experiments/qlab_docs/HANDOFF.md` (blob `40fcbc4`; giống `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f`; `gpu-tier-quant` blob `c2a0112` chỉ thiếu 2 dòng trỏ V16) §1.3, §9, §10, §11, §15.2 (chỉ dòng kỹ thuật chung), §15.4, §15.5;
> `experiments/qlab_docs/HANDOFF_V16.md` (blob `27ac0c4`; không có ở `gpu-tier-quant`) §3, §4, §6.
> **Không trích** (clean-room, kết quả nghiên cứu của phương pháp cũ): HANDOFF.md §1.1–1.2, §2–8, §12–14, §15.1, §15.3, §15.5a, §15.6, §16; HANDOFF_V16 §1, §2, §5 (xem `../README.md` mục "Không chuyển").
> Đường dẫn, tên file, biến `QLAB_*` là của repo cũ.

## A. HANDOFF.md (V10–V14)

#### 1.3 Hạ tầng tính toán

- **Offload engine (V14)** cho mô hình lớn hơn GPU:
  - n lớp đầu nằm trên GPU; các lớp còn lại nằm trong RAM host đã ghim (pinned), được đưa lên GPU qua hook, kèm prefetch trên stream phụ.
  - `resident(layer)` dùng cho các bước theo lớp.
  - Fisher dùng checkpointing theo lớp.
  - Kết quả trùng từng bit với chạy toàn bộ trên GPU (gate trên Qwen2.5-3B).
- **Nạp mô hình theo lớp** (`load_model_layered`): mỗi lớp một file safetensors, kiểm sha256, đọc tuần tự nhiều luồng; khoảng 1,1 GB/s từ gcsfuse.
- **Kernel Triton** (`speed.py`): GEMV/GEMM bit trộn.
  - V13 có kernel fused.
  - V14 có `qgemm_tier` / `qgemm_tier_lohi`: mặt phẳng 2 bit giữ thứ tự hàng gốc; các mặt phẳng bit cao được cộng thêm ở một bước riêng.

### 9. Cách chạy lại

- **Code:** `experiments/qlab/`.
  - `qlab.py`: lõi (GPTQ/RTN/AWQ/rotation/SliM, Fisher, D-R, bộ phân bổ, offload, eval).
  - `jobs.py`: các loại job wq, forq, kv, cnrg, speed, gate_v14, multi.
  - `tier_slim.py`, `speed.py`.
  - `build_jobs.py`: ghép một script Kaggle.
  - `orchestrate.py`: bộ điều phối V10–V13.
- **Release:** `python3 experiments/qlab/release.py [dest]`.
  - Chạy toàn bộ test: `test_qlab`, jobs smoke, `test_tier_slim`, `test_offload`, `test_gate_v14`, `test_speed`, plan gate.
  - Sau đó mới ghi `release/` (gitignored) kèm `RELEASE_OK` và sha256. **Kernel chỉ được dựng từ `release/`.**
  - Khi cây làm việc có thay đổi dở dang của người khác, chạy release trong một git worktree sạch và truyền `dest`.
- **Plan và phân tích:**
  - `make_plan_v14.py` sinh `plan_v14.json` (13 phiên). `analyze_v14.py` sinh `RESULTS_V14.md` và `results_v14.json`. Test: `test_analyze_v14.py`.
  - Có `analyze_v11/12/13.py` tương ứng.
- **Kết quả:** `results/<job>/`, gồm:
  - `results.jsonl`;
  - `nll_<tag>.pt`: NLL từng cửa sổ, dùng cho bootstrap;
  - `zs_<tag>.pt`: đúng/sai từng mẫu zero-shot;
  - `provenance.json`: sha256 của calibration và eval, thiết bị, thời gian;
  - `alloc_*.pt`, `summary*.json`.
  - File `dr_curves*.pt` bị gitignore vì lớn (66–350 MB).
- **Kaggle:**
  - Dataset công khai `acc21/qlab-assets` (**không sửa**) và `acc21/qlab-shared-v14`.
  - Trọng số Llama và Qwen chỉ nằm trong kernel **private** của từng tài khoản: `qlab-m-llama3-70b-p0..p9`, `qlab-m-llama3-8b`, `qlab-m-qwen25-3b`, `qlab-zs-data`; tạo bằng `assets_kernel.py` và `reshard_kernel.py`.
- **Bảo mật:**
  - Token Kaggle và HF nằm ngoài repo; không bao giờ commit (`grep -r KGAT` phải rỗng).
  - Repo công khai: hook pre-commit ẩn danh tên tài khoản thành accNN.

### 10. Bài học hạ tầng (tóm tắt; chi tiết ở LESSONS)

**Kaggle:**
- **GPU tầng cao:** metadata cần `machine_shape` + `competition_sources`.
  - RTX PRO 6000 dùng `generalist-gaming-agent`; L4 dùng `gemma-4-developer-agent`.
  - Tài khoản phải chấp nhận luật cuộc thi trên web.
  - Sai tên shape thì Kaggle **âm thầm cấp T4 hoặc CPU** (A14, A16–A19). Luôn kiểm tra `nvidia-smi` trong log.
- **Giới hạn số phiên:** "Maximum batch CPU/GPU session count" nghĩa là tài khoản đang bận phiên khác (có thể của project khác), không phải bị chặn.
- **Mỗi phiên tốn khoảng 15 phút quota** dù chỉ chạy 2 phút. Hãy gom việc vào một phiên.
- **Gọi `kernels status` bị giới hạn theo IP** (B10). Trạng thái "không rõ" không bao giờ được kích hoạt hành động phá hủy.
- **`/kaggle/input` là gcsfuse:** đọc ngẫu nhiên rất chậm, đọc tuần tự nhiều luồng khoảng 1,1 GB/s. Việc nạp mô hình từng chiếm 38,5% GPU-giờ V13 (A40).

**Máy RTX PRO 6000 trên Kaggle:**
- 95 GB GPU; giới hạn bộ nhớ container khoảng 188 GB; 48 CPU.
- **File ghi vào `/tmp` bị tính vào bộ nhớ container** (A46).
- **Bộ nhớ ghim (pinned) không được trả lại** cho tới khi tiến trình kết thúc (A48).
- **Phiên bị tắt vì hết RAM không để lại traceback.** Log `memory.stat` (anon/file/shmem) ở mỗi ranh giới bước.

**70B:**
- Để trống 50 GB trên GPU; `expandable_segments`.
- Snapshot bằng file nguồn, cộng phát lại AWQ (không chép 141 GB).
- Đặc trưng AWQ để ở RAM không ghim; zero-shot dùng lô 65 536 token.
- Thời gian đo được:

  | Bước | Thời gian |
  |---|---|
  | Nạp mô hình | 2 phút |
  | AWQ | khoảng 100 phút |
  | Pass 1 | khoảng 30 phút |
  | Fisher (128 mẫu) | 13 phút |
  | GPTQ | khoảng 30 phút |
  | Đánh giá | khoảng 6 phút/biến thể |
  | Zero-shot | 33 phút |

**Quy trình:**
- Chạy thử phải dùng **đúng kích thước thật** cho mọi bước: batch đầy, snapshot toàn bộ lớp, mọi phương pháp theo lớp. 4 lỗi hết bộ nhớ ở 70B đều do chạy thử quá nhỏ (A42–A47).
- Tính trước bộ nhớ đỉnh của từng bước theo công thức (token × chiều × byte, tính cả bản tạm).
- Release trước khi đẩy job (B1); không đọc thẳng code đang sửa.
- Một job chạy quá 2× ước tính thì điều tra ngay; watcher phải bắt cả tần suất bất thường (B11).
- Khóa protocol trước khi có số. Sửa đổi sau khi khóa phải ghi là deviation. Không chọn biến thể trên tập test (A23).
- Trước khi khóa một ô, kiểm tra ngân sách có khả thi cho biến thể chính không (A34).
- Hook trong PyTorch mà trả về giá trị sẽ âm thầm thay đầu ra của module (A36).

**Khoa học** (LESSONS mục C):
- Kiểm định proxy trước khi dùng nó để phân bổ.
- Hiệu chỉnh nhiễu cần co về trung vị.
- Smoke không dùng để kết luận.
- Baseline phải đáng tin trước khi so.

### 11. Chi phí và tài nguyên

- **GPU-giờ V14:**

  | Mục | GPU-giờ |
  |---|---|
  | Các job kết quả | khoảng 32 |
  | Các lần 70B bị tắt vì hết bộ nhớ | khoảng 3 |
  | Hai vòng tối ưu kernel | khoảng 4,2 |
  | Chạy bù L70-A | khoảng 2,5 |

- **Quota còn lại** (10/12, trước khi chạy bù xong):
  - Hai tài khoản đang bận project khác: khoảng 26 giờ mỗi tài khoản.
  - Tài khoản dùng chạy bù: khoảng 2,9 giờ sau khi chạy bù.
  - Hai tài khoản 70B: khoảng 3,8 giờ mỗi tài khoản.
  - Năm tài khoản 0,25–0,9 giờ; còn lại 0. Quota được làm mới hàng tuần.

#### 15.2 (trích dòng kỹ thuật chung)
- **Chưa có commit "hoàn tất" cho kernel.** Trước khi dùng tiếp, chạy `python3 experiments/qlab/release.py` để xác nhận mọi test qua (xem 15.5).
  - Đếm thanh ghi không cần GPU: `triton.compile(ASTSource, GPUTarget("cuda", 89, 32))` rồi `ptxas -v`.
  - Bài học: tinh chỉnh từng linear riêng (L2 nguội) không cho tối ưu của cả lớp. Lớp dạng graph chỉ còn 0,83–0,93 tổng thời gian các linear.

#### 15.4 Hạ tầng tài khoản (ẩn danh; quy tắc chung)

- Muốn dùng L4, tài khoản phải **chấp nhận luật cuộc thi `gemma-4-developer-agent` trên web**. Thiếu bước này thì push L4 lỗi, dù quota còn.
- "Maximum batch CPU session count of 5 reached" nghĩa là tài khoản đang chạy kernel của **project khác**. Không xóa các kernel đó.
- `work/account_rules.json` (scratch, ngoài repo) ghi từng tài khoản thuộc loại `t4_only` / `no_l4`.
  - Các ghi chú này từng **sai**; luôn thử lại bằng probe GPU trước khi tin.
  - Đọc quota (`whoami`) sau mỗi 2–3 lần push.
- Hết quota trước khi kết thúc V14. Quota làm mới hàng tuần (12/12).

#### 15.5 Kiểm tra release lúc bàn giao

Ngày 10/12, `TRITON_INTERPRET=1 python3 experiments/qlab/test_speed.py` (CPU, triton 3.9.0) cho kết quả **SPEED TESTS OK** (11 nhóm kiểm tra):
- kernel Triton so với tham chiếu fp32: 176 trường hợp (uniform 2/3/4 bit, tier × 4 biến thể, M = 1/3, split-K, unpack 0/1);
- `job_speed` ở cả backend triton và torch: sai số tương đối tối đa 3,9e-4;
- block table, đếm byte bằng nhau, `tile_align`.

Vậy code kernel WIP ở HEAD đúng về số học. Các test khác của `release.py` (offload, tier_slim, gate, analyze) đã qua ở lần release gần nhất. Chạy lại `release.py` trước khi dựng kernel mới.

## B. HANDOFF_V16.md (V15–V16, 11/12/2026)

### 3. Hạ tầng

#### Orchestrator

- Script: `experiments/qlab/orchestrate.py`.
- Đọc plan qua `QLAB_PLAN`, state ở `QLAB_WORK` (mặc định `/tmp/qlab_work`).
- Tài khoản qua biến môi trường `QLAB_ACC_ENV`: mỗi dòng `user:token`. **Không bao giờ là file trong repo.**
- Luật chính:
  - tối đa 2 GPU và 5 CPU mỗi tài khoản;
  - hàng đợi RTX quá 35 phút thì huỷ và đẩy lại (`QLAB_QUEUE_TIMEOUT_RTX=2100`);
  - **không dùng L4** (`QLAB_USE_L4=0`, lệnh của chủ dự án);
  - cách nhau ít nhất 1,5 s giữa các lần gọi API (`QLAB_API_GAP`);
  - job `t4_ok` hoặc `t4_only` ưu tiên tài khoản T4, trừ job có `no_t4` (QL-A53).
- `account_rules.json` (trong WORK): `t4_only` gồm 3 tài khoản, `no_l4` gồm 16. Tạo lại theo `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`.
- Bản ẩn danh của `account_rules.json`, `assets.json` (mô hình đã stage offline theo tài khoản) và `start_orch.sh` nằm ở `experiments/qlab/ops/`. Khi dùng, thay accNN bằng tên thật (bảng ánh xạ ngoài repo, chủ dự án giữ).

**Lệnh khởi động (container cũ):**
```bash
cd experiments/qlab; export QLAB_PLAN=$PWD/plan_v16.json; export QLAB_ACC_ENV="<user:token mỗi dòng, chủ dự án cấp>"; nohup python3 orchestrate.py > /tmp/qlab_work/orch.log 2>&1 &
```

#### Môi trường Kaggle

- RTX PRO 6000 **không có internet**. Mô hình phải được stage offline thành dataset (QL-A54). Mô hình chưa stage thì cho chạy T4.
- T4 có internet.

#### Release

- `python3 experiments/qlab/release.py` chạy `test_v15`, `test_v16`, `test_offload`, `test_orchestrate_policy`, rồi đóng gói `experiments/qlab/release/`.
- **Phải xanh trước mỗi lần đẩy.** Mỗi job tải đúng bản release (sha ghi trong provenance).

#### Plan và phân tích

- `make_plan_v16.py` → `plan_v16.json`. Thêm wave mới bằng cách thêm hàm và slug `v17-*`; nên tạo `make_plan_v17.py`.
- `analyze_v15.py` → `RESULTS_V15.md` + `results_v15.json`.
- `analyze_v16.py` → `RESULTS_V16.md` + `results_v16.json`.

#### Cú pháp `fisher_srcs`

_(bỏ: cú pháp cấu hình của phương pháp cũ — clean-room; xem nhánh `17` `experiments/qlab_docs/HANDOFF_V16.md` §3)_

#### Tài khoản

- Mọi tên tài khoản Kaggle trong repo phải ẩn danh thành `accNN` (QL-A31, QL-A55).
- Bảng ánh xạ tên thật chỉ nằm ngoài repo.
- Có hook `.git/hooks/pre-commit` cục bộ: tự ẩn danh và chặn token. **Hook không theo clone;** container mới phải tự kiểm `git grep` trước khi commit.
- Lịch sử git cũ vẫn còn tên thật. Xoá cần rewrite history, phải hỏi chủ dự án.

### 4. Lỗi gần đây (không lặp lại)

| ID | Lỗi |
|---|---|
| QL-A49–A51 | Xem `experience_faults/` |
| QL-A52 | Đường dẫn test gắn với session id |
| QL-A53 | Job margin OOM trên T4; `t4_ok` ghi đè `no_t4` |
| QL-A54 | Job RTX cho mô hình chưa stage offline kẹt ở TODO |
| QL-A55 | Tên tài khoản thật lọt vào khoảng 512 file kết quả và log |
| QL-A56 | Tổng quát: sửa một chỗ quên chỗ tương tự (grep mọi nơi + assert bất biến) |
| QL-A57 | Container restart giết orchestrator; slot trống phải lấp ngay |
| QL-A58 | Asset offload thiếu; lỗi lặp ở job anh em → giữ job anh em khi có NEEDS_FIX |
| QL-A59 | PUSHFAIL vì đếm slot lệch → đồng bộ bằng kernels list |
| QL-A60 | Không sleep/poll trong turn |

### 6. Quy tắc bắt buộc (nhắc lại)

- Token Kaggle và HF **không bao giờ** ghi vào file, repo hay memory. Chỉ truyền qua biến môi trường.
- Repo public. Email người dùng là riêng tư. Không ghi tên model AI vào commit.
- Commit kết thúc bằng footer Co-Authored-By / Claude-Session (xem lịch sử).
- Push `git push -u origin <nhánh>`. Không mở PR.
- Không huỷ kernel đang RUNNING của mình.
- RTX hàng đợi > 35 phút → huỷ, kiểm tra toàn bộ code, sửa triệt để, đẩy lại; 5 lần không được → tài khoản khác (`MOVE-ACC`). Hết phiên → đẩy job mới ngay.
- Không sleep hoặc poll trong turn. Dùng background loop hoặc lịch hẹn.
- Tự cập nhật `experience_*`, `*_findings` khi có lỗi hoặc kết quả mới.
- Trả lời chủ dự án bằng tiếng Việt.
- Chế độ tự chủ: chủ dự án cho phép tự chạy, tự đánh giá, tự nghĩ hướng mới. Nhưng **đổi hướng nghiên cứu lớn, mở PR, xoá dữ liệu: hỏi trước.**
