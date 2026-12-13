# HANDOFF_STATUS — Trạng thái nghiên cứu đầy đủ (CDQ / AKV / REQ)

- Repo: `Quantization-AI-1`, nhánh `claude/hopeful-knuth-68qyvp`. Thời điểm chốt: **2026-12-12 ~10:30 UTC**; kiểm toán độ đầy đủ và cập nhật trạng thái tới **~11:25 UTC** (các mục §0.4, §1.8, §2.8, §3.9, §4.1, §5.4 và các dòng ghi "cập nhật 10:40Z").
- Nguồn kế hoạch gốc: `handoff_v3.1/` (bản giải nén của `Quantization_Triple_Research_Handoff_V3.1_CriticalFirst.zip`).
- Quy ước: mọi con số trong tài liệu này lấy từ file được trích dẫn (đường dẫn tương đối từ gốc repo). Những gì chỉ đến từ lời coordinator (không có file) được ghi rõ **[coordinator, chưa có file]**. Tài khoản Kaggle chỉ gọi bằng alias `kNN`.
- Phân loại bằng chứng (theo `tracks/cdq/state/RESEARCH_STATE.md` dòng 3): *identity đã kiểm* / *synthetic đo được* (không phải bằng chứng LLM) / *giả thuyết chưa kiểm* / *kết quả LLM đo được* / *âm tính* / *bị chặn*.
- Số liệu gate trong tài liệu được **tính lại** bằng `gates.py` của release snapshot (`ops/releases/<t>/code/gates.py`) trên `tracks/<t>/results` hoặc `results_superseded`. Lưu ý quan trọng: `gates.py` **ghi đè** `tracks/<t>/state/evidence/<NODE>.json` khi chạy (xem §5.4, phát hiện F-OPS-9); các file evidence đã được khôi phục từ git sau khi chạy, và các lần chạy sau dùng bản sao state trong scratchpad.

---

## 0. Tóm tắt điều hành

### 0.1 Ba câu chốt

> **⚠ ĐÃ LỖI THỜI — xem §8 (kết quả cuối đợt 1, 13/12): REQ dừng (H1 trượt cả 2 họ), CDQ rút claim phương pháp (E08 FAIL, atlas còn), AKV dừng HẲN claim chính (K05_Q và K05_L đều FAIL — static calibration thắng ở cả 2 họ).**

1. **CDQ** (lượng tử hoá trọng số giữ chênh lệch biên quyết định trên cặp phản thực): *hiện tượng* đã được xác nhận trên LLM (E03_Q PASS, 8 cặp quantizer tách được R_cov với CI loại 0). *Phương pháp*: E05-v1 FAIL (không có hàm mục tiêu vi phân nào khả thi). Chủ dự án duyệt **một lần pivot duy nhất** (PREREG v1.3: δ² không chuẩn hoá, λD ∈ {1,3,10}). E05-v2 đang chạy: 1/4 shard xong (λD=10), 3 shard đang xếp hàng. **E05-v2 FAIL ⇒ kết thúc claim phương pháp, chuyển path E (atlas khám phá).**
2. **AKV** (bù sai số K–V đối kháng trong KV cache): K01, K02 và K08 (novelty, sơ bộ) đều PASS. K02 phải chạy 3 lần: bf16 FAIL, fp32 one-pass FAIL, rồi `simc` PASS lúc 10:04Z. Sau đó K03_Q (3 shard) đã được đẩy và đang xếp hàng. **Chưa có bằng chứng LLM nào về cơ chế AKV.**
3. **REQ** (trao đổi route chuyên gia cho MoE lượng tử hoá): R03_O FAIL H1. Phần trao đổi gộp 3 seed = **3.20%** [CI 3.10%, 3.33%], dưới ngưỡng 5%. Chủ dự án duyệt chạy họ Q (Qwen1.5-MoE) làm phép thử H1 thứ hai với cùng ngưỡng (`QTRI_FORCE`). R02_Q đã bị đẩy lại 10 lần vì hàng đợi và vẫn đang xếp hàng. **Phát hiện mới trong lúc viết tài liệu (F-REQ-1, §3.6):** R03_O chạy bằng quantizer **GPTQ**, trong khi R02_O đã chọn và khoá **RTN**. Nguyên nhân là một race trong `ops/qtri.py`. Phát hiện này cần chủ dự án quyết định trước khi coi R03_O FAIL là phán quyết cuối.
   - **Cập nhật 10:40Z (đã xử lý):** race đã sửa (`ops/qtri.py` bước 2b, dòng ~685); bản GPTQ bị đánh dấu INVALID (review 10:39:41Z) và chuyển sang `tracks/req/results_superseded/req-r03-o-s{17,29,43}-gptq-race/` làm dữ liệu chẩn đoán; `nodes.json` đưa R03_O về PENDING; 3 shard RTN đã đẩy lại lúc 10:40Z (cfg `"quant": "rtn"` đã kiểm trong `/tmp/qtri_work/kernels/req-r03-o-s*/script.py`). Do đó **chưa có phán quyết H1 hợp lệ cho họ O**; hậu duệ R04_O–RG_O không còn BLOCKED mà PENDING. Lưu ý: `tracks/req/state/evidence/R03_O.json` vẫn là bản FAIL của lần chạy GPTQ và sẽ bị ghi đè khi gate lần chạy RTN (F-OPS-9) — cần lưu thành `R03_O_gptq_race.json` trước.

### 0.2 Bảng trạng thái 57 node đợt 1 (theo `handoff_v3.1/job_graph_all.csv`, wave=1)

> **⚠ Trạng thái ở mục này là của 12/12 ~10:40Z — đã bị thay thế bởi §8 (kết quả cuối đợt 1).**

Trạng thái "chính thức" lấy từ `ops/state/nodes.json`. Cột "Thực tế" ghi trạng thái theo nghĩa vận hành:
- RUNNING: shard đang xếp hàng hoặc chạy trên Kaggle, theo `/tmp/qtri_work/state.json`.
- BLOCKED: hậu duệ của một node FAIL, theo `handoff_v3.1/PRIORITY_POLICY.md` quy tắc 3.
- PENDING: đã code và chờ điều kiện tiên quyết hoặc chính sách ưu tiên.

Cột "Loại" là priority type trong `handoff_v3.1/PRIORITY_ALL.csv`.

**CDQ (17 node)**

| Node | Loại | Thực tế | Bằng chứng / ghi chú |
|---|---|---|---|
| E01 | 1 | **PASS** | 58/58 check; `tracks/cdq/state/evidence/E01.json`; gate 2026-12-11T17:28Z |
| E02 | 1 | **PASS** (gen v2) | `cdq-e02-m0` code 78f46922b98d; gen-v1 cũ STALE (§1.5.2) |
| CN | 1 | **PASS (sơ bộ, claim thu hẹp)** | `tracks/cdq/state/novelty/CN_AUDIT.md` |
| E03_Q | 1 | **PASS** (gen v2) | 8 cặp đạt; gen-v1 **FAIL** (validity) |
| E04_Q | 2 | PENDING (đã code, 1 shard) | chờ E06;E07;CN theo `PRIORITY_ALL.csv` |
| E03_L | 2 | PENDING (đã code, 3 shard) | chờ E06;E07;CN |
| E04_L | 2 | PENDING (đã code) | sau E03_L |
| E05 | 1 | **RUNNING** (v2); v1 **FAIL** | 1/4 shard v2 xong (`cdq-e05v2-ld10`) |
| E06 | 1 | PENDING, bị chặn bởi E05 | 9 shard đã code (`cdq-e06-*`) |
| E07 | 1 | PENDING, bị chặn bởi E05 | 3 shard (`cdq-e07-code/scale/both`) |
| E08_Q | 2 | PENDING | s29/s43 (s17 tái dùng E05 nếu solver = code) |
| E09_Q | 2 | PENDING | |
| CG_Q | 2 | PENDING (gate NEEDS_REVIEW) | |
| E08_L | 2 | PENDING | 3 seed |
| E09_L | 2 | PENDING | |
| CG_L | 2 | PENDING | |
| CG_ALL | 2 | PENDING | |

**AKV (20 node)**

| Node | Loại | Thực tế | Bằng chứng / ghi chú |
|---|---|---|---|
| K01 | 1 | **PASS** | 22/22 check; `tracks/akv/state/evidence/K01.json` |
| K02 | 1 | **PASS** (lần 3, `simc`) | lần 1 bf16 FAIL, lần 2 fp32 one-pass FAIL (§2.5) |
| K08 | 1 | **PASS (sơ bộ, claim thu hẹp)** | `tracks/akv/state/novelty/K08_AUDIT.md` |
| K03_Q | 1 | **RUNNING** (3 shard b2/b3/b4 đang xếp hàng) | đẩy lúc 10:04Z (`ops/state/events_anon.log`) |
| K04_Q | 1 | PENDING | ghi `K04_Q.m` |
| K05_Q | 1 | PENDING | |
| K06_Q | 1 | PENDING | mech + shift |
| K07_Q | 2 | PENDING | 2k + 8k |
| K09R_Q | 2 | PENDING | 3 seed |
| K09T_Q | 2 | PENDING | runtime |
| KG_Q | 2 | PENDING (gate NEEDS_REVIEW) | |
| K03_L | 2 | PENDING (đã code, 3 shard b2/b3/b4) | chờ K02 (khoa học) + dispatch K06_Q;K08 (`PRIORITY_ALL.csv`) |
| K04_L | 2 | PENDING (đã code, 1 shard; ghi `K04_L.m`) | sau K03_L |
| K05_L | 2 | PENDING (đã code, 1 shard) | sau K04_L |
| K06_L | 2 | PENDING (đã code, mech + shift) | sau K05_L |
| K07_L | 2 | PENDING (đã code, 2k + 8k) | sau K06_L |
| K09R_L | 2 | PENDING (đã code, 3 seed) | sau K07_L |
| K09T_L | 2 | PENDING (đã code, runtime) | sau K07_L |
| KG_L | 2 | PENDING | |
| KG_ALL | 2 | PENDING | |

**REQ (20 node)**

| Node | Loại | Thực tế | Bằng chứng / ghi chú |
|---|---|---|---|
| R01 | 1 | **PASS** | `tracks/req/state/evidence/R01.json` |
| R03N | 1 | **PASS (sơ bộ, có điều kiện)** | `tracks/req/state/novelty/R03N_AUDIT.md` |
| R02_O | 1 | **PASS** | chọn `R02_O.quant = rtn` (`tracks/req/state/selections.json`) |
| R03_O | 1 | **RUNNING** (chạy lại RTN, 3 shard xếp hàng từ 10:40Z trên k11/k04/k05); lần chạy GPTQ = **INVALID** (FAIL H1 3.20% < 5%, chỉ còn là chẩn đoán) | F-REQ-1; `nodes.json` PENDING + review 10:39:41Z |
| R04_O, R05_O, R06_O | 1 | PENDING (chờ R03_O-RTN; trước 10:40Z là BLOCKED) | đã code |
| R07_O, R08_O, R09_O, RG_O | 2 | PENDING (như trên) | đã code (RG_O = gate NEEDS_REVIEW) |
| R02_Q | 2 | **RUNNING** (xếp hàng, ép bằng `QTRI_FORCE`) | đẩy 10 lần từ 03:53Z |
| R03_Q | 2 | PENDING (ép bằng `QTRI_FORCE`) | cần `R02_Q.quant` |
| R04_Q | 2 | PENDING (đã code, 3 shard CPU) | sau R03_Q; chỉ có ý nghĩa nếu R03_Q PASS H1 |
| R05_Q | 2 | PENDING (đã code) | H2; sau R04_Q |
| R06_Q | 2 | PENDING (đã code) | H3; sau R05_Q |
| R07_Q | 2 | PENDING (đã code) | H5 + chất lượng dev; sau R06_Q |
| R08_Q | 2 | PENDING (đã code, 3 seed) | sau R07_Q |
| R09_Q | 2 | PENDING (đã code) | fold/parity; sau R06_Q |
| RG_Q | 2 | PENDING (gate NEEDS_REVIEW) | sau R03/R05–R09_Q + R03N |

Tổng 57 node (bản lúc ~10:30Z, trước khi xử lý F-REQ-1):
- **10 PASS**: E01, E02, CN, E03_Q, K01, K02, K08, R01, R03N, R02_O.
- **1 FAIL**: R03_O.
- **3 RUNNING**: E05, K03_Q, R02_Q.
- **7 BLOCKED**: R04_O–R09_O, RG_O.
- **36 PENDING**: CDQ 12, AKV 16, REQ 8. Không node đợt 1 nào ở trạng thái NOT CODED: mọi node thực nghiệm đợt 1 đều có shard trong `jobs.py`, còn node gate (CG/KG/RG) được tính trong `gates.py`.

**Tổng 57 node sau cập nhật 10:40Z (hiện hành):** 10 PASS (như trên); **0 FAIL**; **4 RUNNING** (E05-v2 3/4 shard xếp hàng, K03_Q 3 shard, R02_Q, R03_O-RTN 3 shard); **0 BLOCKED**; **43 PENDING** (CDQ 12, AKV 16, REQ 15). Trạng thái job lấy từ `/tmp/qtri_work/state.json` (ghi lần cuối 10:49Z): QUEUED = `cdq-e05v2-{pw,ld1,ld3}`, `akv-k03-q-b{2,3,4}`, `req-r02-q`, `req-r03-o-s{17,29,43}`; DONE = 15 job còn lại. **Quan sát lúc kiểm toán 11:22Z:** không thấy tiến trình `qtri`/python nào đang chạy (`ps aux`), nên các job QUEUED trên Kaggle không được theo dõi/gate cho tới khi orchestrator được khởi động lại — cần kiểm ngay (quy tắc §5.3 mục 1). Chưa rõ nguyên nhân (container khởi động lại hay bị dừng chủ động) **[chưa xác minh]**.

### 0.3 Đợt 2 (91 node): đã code / chưa code

| Track | Đã code (có shard trong `ops/releases/<t>/code/jobs.py`) | Chưa code / bị chặn vì asset |
|---|---|---|
| CDQ | E12_Q/L, E14_Q/L, E15_Q/L | E10, E11 (thiếu Qwen2.5-7B / Llama-3.1-8B); E13B/E13 (OmniQuant, EfficientQAT, QuIP#, AQLM, QDPO, Jacobian-matching); E16 (OOD generator); E17; E18/E19 (có điều kiện); E20 (kernel); E12S_*; CFREEZE/E21–E23 (`tracks/cdq/state/RESEARCH_STATE.md` dòng 41–42) |
| AKV | K13_Q/L, K14_Q/L, K15_Q/L, K17_Q/L | K10/K11 (Qwen2.5-7B / Llama-3.1-8B), K12B (code chính thức KIVI/KVQuant/OptR/Argus), K12, K16, K20, K13S/K17S, K18/K19, KFREEZE/K21–K23 (`tracks/akv/state/RESEARCH_STATE.md` dòng 24) |
| REQ | R13_O/Q, R14_O/Q, R15_O/Q | R12B/R12 (baseline ngoài mạnh), R17 (cơ chế nhân quả), R10/R11M/R11M0 (scale: Qwen3-30B-A3B, Mixtral-8x7B), R11 (OLMoE full-depth: asset đã có, chỉ chưa code), R16 (OOD), R18/R19 (rescue có điều kiện), R20+, RALL/RFREEZE/R21–R23 (`tracks/req/state/NEXT_ACTIONS.md` dòng 7) |

Asset đã staging (`ops/assets/specs.json`): Qwen2.5-0.5B/1.5B (+Instruct), Llama-3.2-3B (+Instruct), OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B (2 phần), dữ liệu C4/WikiText-2/ARC/… **Chưa có**: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-30B-A3B-Base, Mixtral-8x7B, code baseline chính thức.

### 0.4 Dòng trạng thái từng node đợt 2 (91 node, kiểm toán 2026-12-12)

> **⚠ Trạng thái ở mục này là của 12/12 ~10:40Z — đã bị thay thế bởi §8 (kết quả cuối đợt 1).**

Nguồn: `handoff_v3.1/job_graph_all.csv` (wave=2), `handoff_v3.1/PRIORITY_ALL.csv` (cột `additional_dispatch_pass`), shard liệt kê bằng cách gọi `jobs({})` của `ops/releases/<t>/code/jobs.py`, gate trong `ops/releases/<t>/code/gates.py`. **Cả 91 node đều PENDING trong `ops/state/nodes.json`; không node nào READY/RUNNING/đã có kết quả**, vì mọi node đợt 2 đều phụ thuộc (trực tiếp hoặc gián tiếp) vào E05/E06/E07 (CDQ), K03–K07 (AKV) hoặc R03–R09 (REQ) chưa PASS. Tổng: **20 node đã code có shard**, 4 node chỉ có gate review (R18/R19), 4 node quyết định (CFREEZE/KFREEZE/RFREEZE/RALL), **63 node chưa code** (trong đó 13 bị chặn trực tiếp vì thiếu asset/code baseline). Tất cả loại ưu tiên = 2.

| Node | Job | Phụ thuộc (khoa học; + dispatch) | Code / chặn |
|---|---|---|---|
| E10 | Qwen 7B scale | CG_Q | CHƯA CODE; bị chặn asset (thiếu Qwen2.5-7B-Instruct) |
| E11 | Llama 8B scale | CG_L | CHƯA CODE; bị chặn asset (thiếu Llama-3.1-8B-Instruct) |
| E12_Q | W2/W4 small model | E06, E07, E03_Q, CN | **đã code**: 2 shard w2/w4 |
| E12S_Q | Scale bitwidth shard | E12_Q, E10 | CHƯA CODE |
| E13B_Q | Strong external baseline | E02 (+dispatch: E06, E07, CN, E03_Q) | CHƯA CODE; bị chặn asset (chưa staging code chính thức OmniQuant/EfficientQAT/QuIP#/AQLM/QDPO) |
| E13_Q | Closest prior-art comparisons | E13B_Q, CG_Q, CN | CHƯA CODE |
| E14_Q | Ablations | E06, E07, E03_Q | **đã code**: 7 shard |
| E15_Q | Calibration efficiency | E06, E07, E03_Q | **đã code**: 4 shard n256–n2048 |
| E16_Q | OOD pilot | E10, CG_Q | CHƯA CODE |
| E17_Q | Scale mechanism | E04_Q, E10 | CHƯA CODE |
| E18_Q | Tail rescue | E14_Q | CHƯA CODE |
| E19_Q | Mixed-bit rescue | E12_Q, CN | CHƯA CODE |
| E20_Q | Serving benchmark | E02, E10 | CHƯA CODE |
| E12_L | W2/W4 small model | E06, E07, E03_L, CN | **đã code**: 2 shard w2/w4 |
| E12S_L | Scale bitwidth shard | E12_L, E11 | CHƯA CODE |
| E13B_L | Strong external baseline | E02 (+dispatch: E06, E07, CN, E03_L) | CHƯA CODE; bị chặn asset (như E13B_Q) |
| E13_L | Closest prior-art comparisons | E13B_L, CG_L, CN | CHƯA CODE |
| E14_L | Ablations | E06, E07, E03_L | **đã code**: 7 shard |
| E15_L | Calibration efficiency | E06, E07, E03_L | **đã code**: 4 shard n256–n2048 |
| E16_L | OOD pilot | E11, CG_L | CHƯA CODE |
| E17_L | Scale mechanism | E04_L, E11 | CHƯA CODE |
| E18_L | Tail rescue | E14_L | CHƯA CODE |
| E19_L | Mixed-bit rescue | E12_L, CN | CHƯA CODE |
| E20_L | Serving benchmark | E02, E11 | CHƯA CODE |
| CFREEZE | Candidate freeze | CG_ALL, E10, E11, E12_Q, E12_L, E12S_Q, E12S_L, E13_Q, E1… | node quyết định (không phải GPU job); chưa có logic |
| E21 | Locked final benchmarks | CFREEZE | CHƯA CODE |
| E22 | Reproduction | E21 | CHƯA CODE |
| E23 | Failure atlas | E21, E22, E17_Q, E17_L, E20_Q, E20_L | CHƯA CODE |
| K10 | Qwen 7B scale | KG_Q | CHƯA CODE; bị chặn asset (thiếu Qwen2.5-7B) |
| K11 | Llama 8B scale | KG_L | CHƯA CODE; bị chặn asset (thiếu Llama-3.1-8B) |
| K12B_Q | External baseline | K02 (+dispatch: K06_Q, K08) | CHƯA CODE; bị chặn asset (chưa staging code chính thức KIVI/KVQuant/OptR/Argus) |
| K12_Q | Strong comparison | K12B_Q, K05_Q, K06_Q, K08 | CHƯA CODE |
| K13_Q | Bitwidth sensitivity | K05_Q, K06_Q, K08 | **đã code**: 3 shard b2/b3/b4 |
| K13S_Q | Scale bitwidth shard | K13_Q, K10 | CHƯA CODE |
| K14_Q | Mechanistic factorial | K03_Q, K04_Q, K05_Q (+dispatch: K06_Q) | **đã code**: 1 shard b2 |
| K15_Q | Anchor design | K04_Q, K05_Q, K06_Q | **đã code**: 1 shard b2 |
| K16_Q | Long-context dev | K06_Q, K07_Q, K08, K10 | CHƯA CODE |
| K17_Q | Head mechanism | K03_Q, K04_Q (+dispatch: K06_Q) | **đã code**: 1 shard b2 |
| K17S_Q | Scale head mechanism | K17_Q, K10 | CHƯA CODE |
| K18_Q | Tail rescue | K05_Q, K06_Q | CHƯA CODE |
| K19_Q | Mixed precision | K13_Q, K08 | CHƯA CODE |
| K20_Q | Packed serving | K02, K07_Q, K09T_Q, K10 | CHƯA CODE |
| K12B_L | External baseline | K02 (+dispatch: K06_L, K08) | CHƯA CODE; bị chặn asset (như K12B_Q) |
| K12_L | Strong comparison | K12B_L, K05_L, K06_L, K08 | CHƯA CODE |
| K13_L | Bitwidth sensitivity | K05_L, K06_L, K08 | **đã code**: 3 shard b2/b3/b4 |
| K13S_L | Scale bitwidth shard | K13_L, K11 | CHƯA CODE |
| K14_L | Mechanistic factorial | K03_L, K04_L, K05_L (+dispatch: K06_L) | **đã code**: 1 shard b2 |
| K15_L | Anchor design | K04_L, K05_L, K06_L | **đã code**: 1 shard b2 |
| K16_L | Long-context dev | K06_L, K07_L, K08, K11 | CHƯA CODE |
| K17_L | Head mechanism | K03_L, K04_L (+dispatch: K06_L) | **đã code**: 1 shard b2 |
| K17S_L | Scale head mechanism | K17_L, K11 | CHƯA CODE |
| K18_L | Tail rescue | K05_L, K06_L | CHƯA CODE |
| K19_L | Mixed precision | K13_L, K08 | CHƯA CODE |
| K20_L | Packed serving | K02, K07_L, K09T_L, K11 | CHƯA CODE |
| KFREEZE | Candidate freeze | KG_ALL, K10, K11, K12_Q, K12_L, K13_Q, K13_L, K13S_Q, K13… | node quyết định (không phải GPU job); chưa có logic |
| K21 | Final benchmarks | KFREEZE | CHƯA CODE |
| K22 | Reproduction | K21 | CHƯA CODE |
| K23 | Failure atlas | K21, K22, K17S_Q, K17S_L, K20_Q, K20_L | CHƯA CODE |
| R12B_O | Baseline prep | R02_O (+dispatch: R06_O, R03N) | CHƯA CODE; bị chặn asset (chưa staging code GEMQ/MoEQuant/OPERA/MENDS) |
| R12_O | Strong baselines | RG_O, R12B_O | CHƯA CODE |
| R13_O | Bitwidth pilots | R05_O, R06_O, R03N | **đã code**: 2 shard w2/w4 |
| R14_O | Oracle ablations | R03_O, R04_O (+dispatch: R06_O) | **đã code**: 3 shard CPU s17/29/43 |
| R15_O | Learnability/efficiency | R05_O, R06_O | **đã code**: 2 shard n2048/n32768 |
| R17_O | Causal mechanism | R03_O, R04_O (+dispatch: R06_O) | CHƯA CODE |
| R18_O | Ranking rescue | R05_O | chỉ có gate review trong `gates.py` (trigger R05 FAIL + capacity CI>0), không có shard |
| R19_O | Load rescue | R07_O | chỉ có gate review trong `gates.py` (trigger R07 FAIL tải + R06 PASS), không có shard |
| R11 | OLMoE full-depth | RG_O | CHƯA CODE |
| R16_O | OOD validation | R11, R07_O | CHƯA CODE |
| R17S_O | Scale mechanism | R11, R17_O | CHƯA CODE |
| R13S_O | Scale bitwidth optional | R11, R13_O | CHƯA CODE |
| R20_O | Hardware benchmark | R11, R09_O | CHƯA CODE |
| R12B_Q | Baseline prep | R02_Q (+dispatch: R06_Q, R03N) | CHƯA CODE; bị chặn asset (như R12B_O) |
| R12_Q | Strong baselines | RG_Q, R12B_Q | CHƯA CODE |
| R13_Q | Bitwidth pilots | R05_Q, R06_Q, R03N | **đã code**: 2 shard w2/w4 |
| R14_Q | Oracle ablations | R03_Q, R04_Q (+dispatch: R06_Q) | **đã code**: 3 shard CPU s17/29/43 |
| R15_Q | Learnability/efficiency | R05_Q, R06_Q | **đã code**: 2 shard n2048/n32768 |
| R17_Q | Causal mechanism | R03_Q, R04_Q (+dispatch: R06_Q) | CHƯA CODE |
| R18_Q | Ranking rescue | R05_Q | chỉ có gate review trong `gates.py` (trigger), không có shard |
| R19_Q | Load rescue | R07_Q | chỉ có gate review trong `gates.py` (trigger), không có shard |
| R10 | Qwen 30B scale | RG_Q | CHƯA CODE; bị chặn asset (thiếu Qwen3-30B-A3B-Base) |
| R16_Q | OOD validation | R10, R07_Q | CHƯA CODE |
| R17S_Q | Scale mechanism | R10, R17_Q | CHƯA CODE |
| R13S_Q | Scale bitwidth optional | R10, R13_Q | CHƯA CODE |
| R20_Q | Hardware benchmark | R10, R09_Q | CHƯA CODE |
| R11M0 | Mixtral smoke optional | RG_O, R03N | CHƯA CODE; bị chặn asset (thiếu Mixtral-8x7B (+ smoke bộ nhớ, BF16 ~94 GB)) |
| R11M | Mixtral external transfer optional | R11M0 | CHƯA CODE; bị chặn asset (thiếu Mixtral-8x7B) |
| RALL | Cross-family gate | RG_O, RG_Q, R10, R11, R12_O, R12_Q | node quyết định (không phải GPU job); chưa có logic |
| RFREEZE | Final freeze | RALL, R13_O, R14_O, R15_O, R16_O, R17_O, R17S_O, R18_O, R… | node quyết định (không phải GPU job); chưa có logic |
| R21 | Locked final | RFREEZE | CHƯA CODE |
| R22 | Reproduction | R21 | CHƯA CODE |
| R23 | Paper evidence report | R21, R22, R20_O, R20_Q | CHƯA CODE |

---

## 1. Track CDQ — Counterfactual Differential Quantization

### 1.1 Giả thuyết và câu hỏi nghiên cứu

Nguồn: `handoff_v3.1/01_CDQ/plan.md` §Executive decision, §01, §02, §07.
- **Bốn điều sẽ biến dự án thành đột phá** (plan dòng 14–18):
  1. *Hiện tượng*: lượng tử hoá bit thấp làm hỏng các tương phản nhạy nghĩa nhiều hơn mức mà sai lệch điểm (pointwise) giải thích được.
  2. *Lý giải toán học*: hiệp phương sai sai số giữa hai đầu vào của một cặp quyết định méo vi phân.
  3. *Solver thực dụng*: giữ nguyên định dạng mã và bytes.
  4. *Kiểm thử âm tính*: xác định khi nào hiện tượng vắng mặt. Nếu hiện tượng không tái lập được thì dừng.
- **RQ1–RQ4** (plan dòng 36–37):
  - **RQ1:** sau khi khớp sai số margin/KL điểm và margin teacher, các phương pháp có khác nhau về méo vi phân không?
  - **RQ2:** khác biệt đó do hiệp phương sai trong cặp, hay chỉ do độ khó mẫu?
  - **RQ3:** tối ưu hình học cặp có cải thiện edit chưa thấy và task ngoài, ở cùng chi phí không?
  - **RQ4:** khi nào hiệu chuẩn điểm là đủ?
- **Định nghĩa** (plan §01):
  - Biên quyết định m = z_A − z_B.
  - D = m(x+) − m(x−).
  - Sai số vi phân δ = e+ − e−.
  - Sai số trung điểm a = (e+ + e−)/2.
- **Mệnh đề**:
  - **Prop. 1**: E[δ²] = E[e+²] + E[e−²] − 2E[e+e−].
  - **Prop. 2**: phân rã anchor/contrast, (e+² + e−²)/2 = a² + δ²/4.
  - **Prop. 3**: cận rủi ro có điều kiện theo margin.
  - Mở rộng theo đồ thị (Laplacian).
  - Đã kiểm ở E01 (§1.4).
- **Năm hướng kỹ thuật** (plan §07):
  - **A**: CDQ rời rạc dẫn bởi đồ thị (phương pháp chính, kiểm qua E05–E09).
  - **B**: CDQ có xét độ cong (JᵀLJ sketch).
  - **C**: phân bổ tốc độ bit theo anchor/contrast (knapsack). CN cảnh báo CFQ là tiền lệ trực tiếp.
  - **D**: hiệu chuẩn vi phân theo nhóm xấu nhất (CVaR).
  - **E**: atlas khám phá thuần. Đây là đích dừng nếu phương pháp thất bại (PREREG v1.3).
- **Ngân hàng 30 ý tưởng sàng lọc** (plan dòng 145–146):
  1. hiệp phương sai có dấu so với RMS;
  2. cạnh relevant so với nuisance;
  3. phân vị margin;
  4. phân tầng theo độ tự tin của teacher;
  5. hoán vị nhãn;
  6. độ dài distractor;
  7. ghép template held-out;
  8. đảo hướng edit;
  9. chuẩn hoá theo bậc;
  10. tính nhất quán đường đi nhiều bước;
  11. mode phổ;
  12. anchor rời;
  13. định vị nhiễu xuyên lớp;
  14. khôi phục khối thưa;
  15. khớp KL ngang nhau;
  16. placebo cạnh xáo trộn;
  17. đối chứng Jacobian hướng ngẫu nhiên;
  18. edit hữu hạn so với Jacobian vô cùng bé;
  19. phần dư tuyến tính hoá;
  20. trust region cho bước mã;
  21. chỉ mã so với có scale;
  22. ngân sách bit hỗn hợp;
  23. CVaR đuôi;
  24. tập teacher sai;
  25. trôi độ bất định;
  26. chuyển ngôn ngữ;
  27. cặp tương phản tự nhiên;
  28. instruct so với base;
  29. nhất quán nhánh suy luận;
  30. parity runtime.

  **Chưa ý nào được kiểm trên LLM**, trừ (2), (3) và (16) ở mức mô tả, đi kèm E03/E05.

### 1.2 Cơ chế và lập luận

- Có hai loại sai số. Sai số common-mode dịch cả hai quyết định nhưng giữ tương phản. Sai số vi phân làm phẳng hoặc đảo tương phản. Anchor là bắt buộc, vì một mô hình có thể giữ tương phản mà sai cả hai nhãn (plan §01 Failure modes).
- **R_cov** = E[δ²]/(E[e+²]+E[e−²]):
  - R_cov > 1: sai số hai đầu **ngược dấu**, tương phản bị khuếch đại.
  - R_cov < 1: sai số hai đầu cùng dấu, triệt tiêu một phần.
  - Bản thân đẳng thức này không phải bằng chứng. Chỉ độ chênh R_cov giữa các quantizer mới là bằng chứng (`tracks/cdq/state/PREREG.md` §Operationalization).
- **Các phép rút gọn giới hạn novelty** (`CN_AUDIT.md` §4):
  1. δ² bình phương = pointwise + một số hạng chéo. Vì vậy phải có đối chứng *diag-matched*, bỏ riêng số hạng chéo.
  2. Đồ thị đầy đủ tương đương sai số điểm đã khử tâm. Vì vậy giá trị phải nằm ở **cạnh thưa được thiết kế**.
  3. Tuyến tính hoá theo lớp tương đương GPTQ với H + αΔXΔXᵀ (Fair-GPTQ). Vì vậy dạng theo lớp không có tính mới.
  4. Giới hạn vô cùng bé tương đương Jacobian matching (FINE/LGP).
- **Chẩn đoán E05-v1** (`PREREG.md` addendum v1.3): v1.2 tối thiểu hoá Huber(δ/max(1,|Dθ|)) có trọng ω trên cạnh relevant + nuisance + paraphrase, trong khi DNR là RMS **không chuẩn hoá** của δ chỉ trên cạnh relevant primary. Đây là **lệch giữa hàm mục tiêu và metric**, không phải bug.

### 1.3 Tiêu chí tiền đăng ký (PREREG) và mọi addendum

File `tracks/cdq/state/PREREG.md` (threshold_version hiện tại `CDQ-PREREG-v1.3-2026-12-12`).

**v1.0 (2026-12-11)**
- E01: mọi identity ≤ 1e-8.
- E02:
  - nhãn hợp lệ ≥ 95%;
  - |Δm| teacher rescore ≤ 1e-3;
  - |Δm| dequant ≤ 1e-3;
  - roundtrip chính xác.
- E03_Q:
  - Validity: teacher eligibility ≥ 0.30 ở **mọi** family trên cả dev lẫn mech, và ≥ 100 cạnh mech primary.
  - PASS khi có ≥ 1 bit-width mà một cặp quantizer có ΔR_cov trên mech với CI 95% loại 0 và |ΔR_cov| ≥ 0.05, đồng thời cùng dấu trên dev.
- E05 (chỉ dev), điều kiện viable:
  - CI trên của ΔDNR(arm − pointwise) < 0;
  - retention giảm ≤ 1 pp;
  - KL text ≤ 1.05 × pointwise.
  - Không arm nào viable thì FAIL.
- E06:
  - Cạnh thật phải thắng **từng** đối chứng: shuffled, random-edit, endpoint-only (λD=0), diag-matched.
  - Kiểm bằng Holm, p < 0.05; retention không tệ hơn quá 1 pp.
  - Đối chứng diag-matched được CN yêu cầu thêm (siết chặt).
- E07: solver có objective dev thấp hơn GPTQ init; nếu chênh trong 0.5% thì ưu tiên code-only.
- CG:
  - DNR giảm ≥ 10%;
  - retention ≥ +2 pp với CI > 0;
  - PPL giảm ≤ 2%;
  - macro giảm ≤ 1 pp;
  - nhóm xấu nhất giảm ≤ 5 pp;
  - bytes giống hệt.

**v1.1 (2026-12-11; trước mọi kết quả E04/E08/E09/E12/E14/E15)**: thêm ngưỡng cho các node đó (PREREG dòng ~205–225).
- E04 là chẩn đoán: PASS nghĩa là phép đo hợp lệ, kể cả khi kết quả âm. Null RMS-matched có tỷ số trong [0.9, 1.1], khôi phục 4 khối.
- E08: mọi seed phải có DNR(cdq) < DNR(pointwise) và retention ≥; CI gộp seed của ΔDNR có cận trên < 0.
- E09: WikiText-2 validation PPL tăng ≤ 2%; macro ARC-E/C, HellaSwag, PIQA, WinoGrande giảm ≤ 1 pp.
- E12/E14/E15: chẩn đoán.
- CG_ALL: gộp Q + L.

**v1.2 (2026-12-12): revise generator sau khi E03_Q eligibility FAIL; đăng ký TRƯỚC khi chạy lại**
- Bằng chứng dùng, chỉ lấy từ fit/dev:
  1. độ chính xác teacher theo template trên dev;
  2. screen CPU cục bộ bằng Qwen2.5-1.5B-Instruct;
  3. probe tổng hợp F3 ngoài mọi split.
- Phát hiện:
  - Teacher của F3 v1 ở mức may rủi, thiên lệch về lựa chọn thứ hai (bỏ qua các con số).
  - F4 v1 gần may rủi.
  - Template OR của F2 có eligibility fit = 0.0.
- Thay đổi:
  - F2: mọi luật dùng ngữ nghĩa AND, kèm luật từ chối.
  - F3: toán hạng 1–25, khoảng cách ≥ 5, chỉ hỏi "more", lựa chọn mang theo số đếm.
  - F4: hộp 3 bước "which ball remains"; bindings gồm 2 biến, 1 lần ghi đè, 1 lệnh print.
- Screen v2:

  | Split | F1 | F2 | F3 | F4 |
  |---|---|---|---|---|
  | fit | .716 | .95 | .575 | .886 |
  | dev | .829 | .95 | .762 | .821 |

  Đây chỉ là bằng chứng sàng lọc.
- Power: dev 1024 cặp, mech 4000 cặp (trước là 512 / 2000).
- E02 có thêm một gate screen teacher fit/dev (≥ 0.30 mỗi family).
- Mọi output E02/E03 v1 bị đánh dấu STALE và giữ lại làm bằng chứng âm.

**v1.3 (2026-12-12): pivot hàm mục tiêu E05-v2. Pivot DUY NHẤT, được chủ dự án duyệt, đăng ký TRƯỚC khi chạy E05-v2**
- L_diff = mean(δ²), không chuẩn hoá σ, không Huber, không ω.
- Cạnh dùng: relevant, với cả hai đầu teacher đúng trên fit và |m_θ| ≥ 0.5 (đúng định nghĩa primary của DNR).
- Giữ nguyên KL, anchor λA = 0.25, λM = 0.
- Lưới λD = {1, 3, 10}; pointwise chạy lại bằng cùng code.
- Giữ nguyên:
  - solver A;
  - ngân sách mỗi arm;
  - mã khởi tạo GPTQ;
  - tiêu chí viable và luật chọn;
  - chỉ xét dev, không nhìn mech/test.
- Nếu PASS: E06 diag-matched đổi sang dạng `sqdiag`; selection có thêm `E05.objective = v13`.
- **Luật dừng: E05-v2 FAIL ⇒ claim phương pháp CDQ kết thúc ⇒ path E.** Sẽ không đăng ký thêm bất kỳ thay đổi nào về hàm mục tiêu, λ hay tập cạnh.

### 1.4 Thí nghiệm đã chạy: kết quả hiện hành

**E01 (CPU cục bộ, float64): PASS, 58/58 check** (`tracks/cdq/results/cdq-e01/out/e01_checks.json`; gate tính lại hôm nay cho cùng kết quả)
- Các identity Prop. 1/2/3 đúng.
- Dạng toàn phương đồ thị, PSD, nullspace, γI+L PD, JᵀLJ.
- Gradient hữu hạn của toàn bộ objective có sai số tương đối < 1e-6.
- Pack/unpack ở 2/3/4/8 bit; công thức byte.
- Tái lập chính xác `handoff_v3.1/01_CDQ/toy_results.json`.
- **Synthetic, không phải bằng chứng LLM.** Lattice 4-D vét cạn (10 seed, λD = 0.5): objective cạnh chọn **cùng mã** với pointwise ở 10/10 seed, ở mọi bit-width. Kết quả null. Chỉ ở W2, đối chứng shuffled-edge mới chọn mã khác (`toy_lattice_bits.json`: W2 `frac_seeds_changed` = 0.0, test_point_mse pointwise = edge = 0.19998). Điều này khớp nhận định trong handoff rằng đòn bẩy trên lattice yếu (`RESEARCH_STATE.md` dòng 12–13).

**E02 (Qwen2.5-0.5B smoke + screen teacher; `tracks/cdq/results/cdq-e02-m0/`, code 78f46922b98d): PASS**
- Kiểm tra cơ bản:
  - label_valid_frac 1.0;
  - teacher rescore max |Δ| 0.0;
  - dequant logit diff 0.0;
  - roundtrip, ID duy nhất, giá trị hữu hạn đều đạt.
- Screen teacher, eligibility theo family (tổng):

  | Teacher | Split | F1 | F2 | F3 | F4 | Tổng |
  |---|---|---|---|---|---|---|
  | Qwen2.5-1.5B-Instruct | fit | .75 | .95 | .60 | .90 | .80 |
  | Qwen2.5-1.5B-Instruct | dev | .775 | .925 | .775 | .85 | .831 |
  | Llama-3.2-3B-Instruct | fit | — | — | — | — | .881 |
  | Llama-3.2-3B-Instruct | dev | — | — | — | — | .919 |

  Với Llama, F4 thấp nhất trên fit (.775).
- Solver smoke:
  - Code: 256 bước được chấp nhận, 0.91 s, VRAM 12.8 GB.
  - Scale: 2 bước, 1.54 s, VRAM 16.1 GB.
  - Rủi ro "Solver A từ chối mọi đề xuất" (thấy trên mô hình ngẫu nhiên tí hon, `RESEARCH_STATE.md` dòng 47–50) **không lặp lại** trên mô hình thật.

**E03_Q (Qwen2.5-1.5B-Instruct, W2/W3/W4 × RTN/GPTQ/AWQ + null RMS-matched; generator v2; `cdq-e03q-w{2,3,4}`): PASS**
- Validity:
  - dev: eligibility .839, 287 cạnh primary; theo family F1 .814, F2 .942, F3 .756, F4 .845.
  - mech: eligibility .759, **1012 cạnh primary** (≥ 100); theo family F1 .708, F2 .557, F3 .887, F4 .903.
- Từng cell trên mech (n = 1012):

| Cell | DNR | R_cov | Retention dấu cặp | margin RMSE | Retention dự đoán bởi margin-only Φ(−\|m\|/σ) |
|---|---|---|---|---|---|
| rtn_w2 | 1.087 | 1.487 | .242 | 6.11 | .575 |
| gptq_w2 | 1.057 | 1.343 | .168 | 6.41 | .560 |
| awq_w2 | 1.023 | 1.535 | .057 | 5.57 | .603 |
| rtn_w3 | .991 | 1.716 | .118 | 4.98 | .638 |
| gptq_w3 | .976 | 1.539 | .037 | 5.05 | .634 |
| awq_w3 | .604 | 1.079 | .473 | 4.24 | .691 |
| rtn_w4 | .453 | 1.088 | .505 | 2.76 | .826 |
| gptq_w4 | .391 | 1.238 | .675 | 2.15 | .887 |
| awq_w4 | .317 | .945 | .742 | 2.01 | .900 |
| null (rtn/gptq) w2 | 1.039 / 1.044 | 1.430 / 1.541 | .182 / .120 | | |
| null w3 | .948 / 1.000 | 1.592 / 1.583 | .157 / .064 | | |
| null w4 | .489 / .585 | 1.505 / 1.453 | .621 / .559 | | |

- ΔR_cov trên mech, có CI 95%, kèm điểm ước lượng trên dev. **8 cặp đạt** (|Δ| ≥ .05, CI loại 0, cùng dấu trên dev):

  | Cặp | Δ mech | CI 95% | Δ dev |
  |---|---|---|---|
  | awq−gptq W2 | +.192 | [.149, .236] | +.227 |
  | gptq−rtn W2 | −.144 | [−.194, −.094] | −.151 |
  | awq−gptq W3 | −.460 | [−.500, −.418] | −.547 |
  | awq−rtn W3 | −.637 | [−.681, −.592] | −.609 |
  | gptq−rtn W3 | −.177 | [−.198, −.156] | −.063 |
  | awq−gptq W4 | −.293 | [−.331, −.256] | −.365 |
  | awq−rtn W4 | −.143 | [−.182, −.102] | −.284 |
  | gptq−rtn W4 | +.150 | [.108, .192] | +.081 |

  awq−rtn W2 **không đạt**: +.048, CI [.002, .095], |Δ| < .05.
- So với null (mô tả):
  - gptq W2 −.198 [−.246, −.151];
  - rtn W2 +.056 [.006, .106];
  - gptq W3 −.044 [−.077, −.013];
  - rtn W3 +.124 [.081, .166];
  - gptq W4 −.215;
  - rtn W4 −.417.

  RTN ở W2/W3 có R_cov **tệ hơn** null ngẫu nhiên cùng RMS. GPTQ thì tốt hơn null.
- Nguồn: `/tmp` output của `gates.py E03_Q`, khớp với `tracks/cdq/state/evidence/E03_Q.json`.
- **Diễn giải** (mô tả, không phải claim đã gate):
  1. Ở W2/W3, DNR ≈ 1: sai số vi phân lớn bằng chính tương phản của teacher. Retention dấu cặp chỉ còn 4–24%, tức tương phản gần như bị phá hủy ở mô hình 1.5B.
  2. R_cov > 1 gần như khắp nơi: sai số hai đầu cặp có xu hướng **ngược dấu** (khuếch đại), trừ AWQ W4 (.945).
  3. Bộ dự đoán margin-only luôn **ước lượng quá cao** retention (ví dụ gptq_w3: dự đoán .634, thực tế .037). Brier của nó tệ hơn hằng số (.398 so với .035). Điều này ủng hộ RQ1/RQ2 ở mức mô tả.
  4. AWQ giữ tương phản tốt nhất ở W3/W4.

**E05-v1 (Qwen2.5-1.5B-Instruct W3, solver A, mã khởi tạo GPTQ chung sha `74404fb9af4922e3`; dev, n = 287 cạnh): FAIL**
- Nguồn: `tracks/cdq/state/evidence/E05.json` @HEAD, PREREG v1.2.
- Các shard `cdq-e05-{pw,ld01,ld03,ld1}` (code 78f46922b98d) **vẫn nằm trong `tracks/cdq/results/`**, không bị chuyển sang superseded.

| Arm | DNR dev | Retention | KL text | PPL | Bước chấp nhận | ΔDNR vs pw [CI] | ΔRetention [CI] | Viable |
|---|---|---|---|---|---|---|---|---|
| pointwise (λD=0) | .358 | .801 | .583 | 38.48 | 12096 | — | — | — |
| λD=0.1 | .503 | .718 | .586 | 39.03 | 9664 | +.144 [.114, .176] | −8.4 pp [−13.6, −2.8] | không |
| λD=0.3 | .435 | .760 | .681 (×1.17) | 42.49 | 28416 | +.076 [.049, .105] | −4.2 pp [−9.1, +0.7] | không |
| λD=1 | .377 | **.899** | .568 | 37.50 | 12928 | +.019 [−.009, .048] | **+9.8 pp [4.9, 14.6]** | không (CI trên của ΔDNR ≥ 0) |

- Audit (PREREG v1.3): **không có bug**. Bằng chứng:
  - mã khởi tạo dùng chung;
  - số hạng diff có đi tới optimizer;
  - số hạng diff trên dev giảm đơn điệu từ .459 xuống .263.
- Nhận xét:
  - λD=1 **cải thiện retention đáng kể** (+9.8 pp, CI > 0) và KL không tăng, nhưng DNR không giảm.
  - Bản thân refinement pointwise đã kéo DNR dev từ .902 (gptq_w3 trong E03, dev) xuống .358. Lưu ý: hai lần chạy khác nhau, chỉ dùng để tham chiếu.

**E05-v2 (PREREG v1.3, code e6ef03166ed0): RUNNING, mới có 1/4 shard. Gate hiện trả về BLOCKED (thiếu pw/ld1/ld3)**
- `cdq-e05v2-ld10` (`tracks/cdq/results/cdq-e05v2-ld10/out/cells.jsonl`, `arms.jsonl`), trên dev:

  | Metric | Giá trị |
  |---|---|
  | DNR_primary | **.210** |
  | Retention dấu cặp | **.934** |
  | contrast_dir_retention | .997 |
  | R_cov | .525 |
  | Nuisance violation | .030 |
  | KL text | .511 |
  | PPL | 36.07 |
  | Bước chấp nhận | 59776 |
  | grad evals | 500 |
  | Bytes | 515 633 664 (bằng pointwise) |
  | pack_roundtrip_ok | đúng |

  DNR theo family: F1 .108, F2 .150, F3 .238, F4 .374. Retention F4 .83.
- **Chưa so sánh được**, vì pointwise v2 (`cdq-e05v2-pw`) chưa chạy. So với pointwise **v1** (.358 / .801 / KL .583) thì có vẻ tốt hơn. Nhưng đó là code khác (dù cùng sha mã khởi tạo `74404fb9af4922e3`). **Chưa phải kết quả gate.** Số trên mech của shard này **cố ý không được đưa vào đây** (luật chỉ xét dev).

### 1.5 Kết quả bị thay thế và lý do (bằng chứng âm, giữ lại)

1. **E03_Q gen-v1** (`tracks/cdq/results_superseded/cdq-e03q-w{2,3,4}-gen-v1/`, code 8c68d8405911; evidence ở commit `3fee691`): **FAIL vì validity**. Teacher eligibility < 0.30:
   - dev F3 .048, F4 .119;
   - mech F2 0.0, F3 0.0, F4 .248.

   Mech chỉ có 162 cạnh primary (F1 124, F4 38), với dev .474 và mech .243.

   Trên 162 cạnh đó vẫn có 3 cặp đạt về số học (awq−gptq W3 −1.080 [−1.162, −1.001]; awq−rtn W3 −1.095; awq−rtn W4 −.630), nhưng bị loại vì điều kiện validity.

   **Lưu ý mâu thuẫn tài liệu:** `tracks/cdq/state/RESEARCH_STATE.md` dòng 46 viết "R_cov CIs on mech all straddle 0". Điều này không khớp với evidence đã lưu (3 cặp có CI loại 0). Kết luận FAIL không đổi.
2. **E02 gen-v1** (`cdq-e02-m0-gen-v1`, code a939d80ecb5b): lúc đó PASS theo v1.1. Theo v1.3, nó sẽ FAIL vì thiếu `teacher_screen`. Teacher dev smoke eligibility chỉ .18 (F3 = F4 = 0). Đây là tín hiệu sớm bị bỏ lỡ về generator.
3. **E05-v1**: xem §1.4. Giữ làm kết quả âm. `state/evidence/E05.json` hiện vẫn là bản v1 FAIL, nhưng sẽ bị orchestrator **ghi đè** khi gate E05-v2 chạy (F-OPS-9). Bản gốc còn trong git, commit `3094d07`.

### 1.6 Rủi ro

- **R-CDQ-1**: E05-v2 có thể FAIL lần nữa, và theo luật đó là lần cuối. Rủi ro này cũng ảnh hưởng toàn bộ E06–E09/CG.
- **R-CDQ-2**: novelty ở dạng "reweighted distillation + Hessian augmentation" (CN R5). Bắt buộc có diag-matched, differential-Hessian GPTQ, JVP/LGP, QDPO.
- **R-CDQ-3**: tên "CDQ" trùng với CDQuant (NeurIPS 2024, cũng là solver coordinate descent). CN khuyến nghị đổi tên (CN R6).
- **R-CDQ-4**: path C có tiền lệ CFQ (CN R7).
- **R-CDQ-5**: eligibility F2 trên mech chỉ .557 (gần ngưỡng .30 hơn các family khác). F4 có DNR cao nhất ở ld10.
- **R-CDQ-6**: nguy cơ trôi chat-template theo ngày đối với Llama, đã khoá ngày "26 Jul 2024" (`RESEARCH_STATE.md` dòng 31).
- **R-CDQ-7**: E10/E11 không có asset nên dù CG_Q/CG_L PASS cũng không mở được scale.

### 1.7 Hướng phát triển, kế hoạch tiếp theo, điều kiện dừng

- **Trước mắt** (`tracks/cdq/state/NEXT_ACTIONS.md` mục v1.3):
  - Chạy xong `cdq-e05v2-pw/ld1/ld3`, rồi gate E05.
  - Nếu **PASS**: mở E06 (9 shard, ~13.7 h ước tính) song song với E07 (3 shard, ~9 h). Chúng kế thừa `E05.objective = v13` và `E05.lambda_D`. Sau đó:
    - E08_Q (s29, s43) → E09_Q → CG_Q;
    - khi slot Type-2 cho phép: E03_L, E04_Q, E04_L, E12/E14/E15;
    - CG_Q PASS mở E10, nhưng cần asset Qwen2.5-7B.
  - Nếu **FAIL**: dừng claim phương pháp, chuyển **path E**: atlas khám phá dựa trên E03_Q (đã PASS), E03_L, E04_Q/L. Không đăng ký thêm thay đổi objective.
- Ước tính thời gian `est_h` (lấy từ `ops/releases/cdq/code/jobs.py`) đang quá cao. Thời gian chạy thực đo được chỉ 3–9 phút mỗi shard (`*/out/meta.json` `wall_s`: E03 185–257 s, E05 419–522 s). Cần thay bằng số đo.
- Đợt 2 còn phải code: E10/E11, E13B/E13, E16, E17, E20 (`NEXT_ACTIONS.md` mục 4). Kiểm tra novelty lại (re-audit CN) trước CFREEZE.

### 1.8 Bổ sung kiểm toán (mục còn thiếu so với nguồn)

**Từ kế hoạch gốc `handoff_v3.1/01_CDQ/plan.md`:**
- **Gate 1 (plan §10) — quy tắc dừng/pivot gốc:**
  - Hiện tượng E03 vắng mặt ⇒ dừng CDQ, không mở rộng GPU. (E03_Q gen-v2 đã PASS nên quy tắc này hiện không kích hoạt.)
  - Placebo ghép cặp (shuffled) ngang CDQ ⇒ dừng claim novelty chính (kiểm ở E06).
  - DNR cải thiện nhưng hành vi quyết định (retention/correctness) không ⇒ phân tích theo dải margin, **không** gọi là thành công.
  - Chỉ solver thất bại ⇒ được **một** fallback có kiểm soát qua E07: Solver B (tối ưu scale `s = softplus(α)+ε`, mã cố định, AdamW lr 1e-4–1e-3, 100–500 bước, có thể gán lại mã gần nhất một lần; STE với trọng số nổi là biến thể limited-QAT riêng). Solver B chỉ hợp lệ nếu ghi rõ phân loại phương pháp và có đối chứng EfficientQAT (plan §04).
  - Eligibility teacher < 30% ở một family ⇒ sửa generator trên fit/dev, đăng ký lại (đã xảy ra: PREREG v1.2).
  - ORCHESTRATION §3: E06 FAIL ⇒ không mở scale candidate; phân tích âm vẫn được chạy.
- **Lưới λ gốc** (plan §03): λK=1, λA=0.25, λD ∈ {0, 0.1, 0.3, 1}, λM ∈ {0, 0.1}, λR=0.01; λD=0 cùng optimizer/dữ liệu là đối chứng then chốt. E05-v1 đã dùng λD ∈ {0, .1, .3, 1}; v1.3 đổi sang {1, 3, 10} với δ² không chuẩn hoá.
- **Định dạng** (plan §03): affine nhóm 128 theo kênh vào, W3A16 trước rồi W2/W4; bit hiệu dụng = 8 × bytes serialized / N_q (3-bit + scale/zero fp16 ⇒ ~3.25 bit/trọng số trước padding). Không thêm ma trận/adapter; tốc độ phải đo thật.
- **Mô hình** (plan §08): M0 Qwen2.5-0.5B-Instruct (smoke), M1 Qwen2.5-1.5B-Instruct (screen), M2 Qwen2.5-7B-Instruct (scale), M3 Llama-3.2-3B-Instruct (family 2), M4 Llama-3.1-8B-Instruct (scale, cần quyền truy cập), **M5 Mistral-7B-Instruct-v0.3 (family holdout nếu có — chưa staging, chưa nhắc ở đâu khác trong tài liệu này)**.
- **Baseline bắt buộc** (plan §08): BF16, RTN, GPTQ, AWQ, OmniQuant, EfficientQAT, QuIP#/AQLM cùng ngân sách bit; so sánh nhân quả cùng init/đồ thị/ngân sách token/solver (λD=0 vs >0), shuffled pairing, margin loss pointwise, Jacobian matching. Benchmark cuối: WikiText-2 test PPL, ARC-C, HellaSwag, PIQA, WinoGrande, MMLU, GSM8K (lm-eval-harness pin phiên bản).
- **Đối chứng mạnh về dữ liệu** (plan §05 Strong controls): endpoint giống hệt cho pointwise, cạnh xáo trong tầng family/margin, endpoint lấy mẫu lại cùng phân phối biên, nuisance-only, relevant-only, edit token ngẫu nhiên, calib văn bản tự nhiên; **audit thủ công 100 cặp ngẫu nhiên trước freeze** (chưa làm).
- **Đo lường** (plan §08): bootstrap ghép cặp cụm theo `world_id` 10 000 lần; seed là bản sao hiệu chuẩn, không phải prompt độc lập; Holm cho kiểm định phụ.
- **Gate 2 / sẵn sàng bài báo** (plan §12, mục tiêu chứ không phải kết quả): cùng bytes và compute hiệu chuẩn, cải thiện so với pointwise khớp và baseline ngoài mạnh nhất (≥ 10% DNR, ≥ 2 pp retention, CI loại 0); cùng chiều trên ≥ 2 family **và** ≥ 2 bit-width kể cả scale ≥ 7B; macro giảm ≤ 1 pp, PPL ≤ 2%; latency trong ±5% median; nếu không tổng quát hoá sang cặp tự nhiên viết độc lập thì không claim độ bền ngữ nghĩa tổng quát.
- **Phản biện dự kiến** (plan §12): novelty ("chỉ là Jacobian/relational distillation"), lý thuyết ("identity tầm thường"), dữ liệu ("nhãn tổng hợp dạy task"), metric ("tối ưu trực tiếp DNR"), hệ thống ("cùng bit, không nhanh hơn"), tối ưu ("local search yếu"), tổng quát hoá ("chỉ một family"). Mỗi mục có đối chứng tương ứng trong E06/E13/E14/E16/E20.
- **Quan sát toy phản trực giác** (plan Phụ lục): nhiễu opposite-mode có differential MSE 2.62 nhưng pair sign retention .803, **cao hơn** common-mode (.614) — hiệp phương sai cho biết độ trung thực tương phản, không phải bộ dự đoán tính đúng phổ quát. Lattice toy: mã chọn khác pointwise ở 5% seed (1/20). Đây là lý do bắt buộc anchor/margin/correctness control.
- **Ngân sách kế hoạch** (plan §10–11, không phải số đo): đợt 1 ~53–117 GPU-h, đợt 2 ~191–437 GPU-h, tổng ~244–554 (+25% dự phòng ≈ 305–693). Thực đo tới nay: mỗi shard GPU 3–9 phút (§1.7).

**Từ `tracks/cdq/state/RESEARCH_STATE.md` (chi tiết cài đặt ảnh hưởng diễn giải, chưa có ở trên):**
- Quantizer là **bản tự cài lại** cùng định dạng pack: GPTQ-reimpl (không true-sequential, không act-order, damp 1%), AWQ-reimpl (tìm scale + clip, gộp vào RMSNorm/up_proj; **bỏ qua o_proj khi có GQA**). Vì vậy kết luận "AWQ giữ tương phản tốt nhất" ở E03_Q là về các bản tự cài này, không phải bản chính thức.
- Đã cài sẵn đối chứng Fair-GPTQ (H + a·ΔXΔXᵀ, a = tr(H)/tr(D)) và pairs-as-calibration GPTQ (dùng ở E06 `cdq-e06-gptqv`).
- Data engine: template split theo hạng SHA-256 (fit 4 / dev 2 / mech 2 / test 1 template mỗi family), split test bị khoá.
- E04: null matched-RMS trong định dạng (RTN + bước ±1 ngẫu nhiên hợp lệ, smoke ratio ≈ 1.00), khôi phục FP các khối {0, L/3, 2L/3, L−1}.

**Từ kết quả `cdq-e05v2-ld10` (bổ sung số liệu dev, cùng nguồn `out/cells.jsonl`, `meta.json`):** DNR_relevant_all .250, DNR family macro .218, diff_rmse_primary 2.61, correct_pair_rate_relevant .892 (teacher .865), nuisance_abs_drift .781; `arms.jsonl`: ppl_rel_increase .724 (so với FP), dev_objective 46.8; wall 497 s, VRAM đỉnh 26.4 GB, xong 10:10:08Z trên k11 (xếp hàng 0 phút). **Không phải kết quả gate.**

**Thời gian chạy thực các shard E05-v1** (`cdq-e05-*/out/meta.json`): pw 419 s, ld01 463 s, ld03 498 s, ld1 522 s; VRAM 26.4 GB. E03_Q: 185–257 s, 14.9 GB. E02 (gen v2): 187 s.

---

## 2. Track AKV — Antagonistic Key–Value Quantization

### 2.1 Giả thuyết

Nguồn: `handoff_v3.1/02_AKV/plan.md` dòng 3–8, 43–47.
- **Giả thuyết chính:** lượng tử hoá K làm thay đổi phân bố attention. Lượng tử hoá V *có thể bù lại* độ dịch đầu ra đó, thay vì chỉ tối thiểu sai số tái tạo riêng lẻ. Tương tác âm chỉ có ích khi tổng sai số giảm trên query tương lai chưa thấy và chất lượng end-to-end tăng.
- **Các điều kiện bác bỏ:**
  - mã hoá riêng rẽ có tính attention ở cùng ngân sách cho kết quả ngang bằng;
  - lợi ích biến mất khi dùng anchor nhân quả, khi query dịch chuyển, hoặc khi giải mã gia tăng;
  - độ trễ encoder ăn mất lợi ích bộ nhớ;
  - đã có công trình tương đương.
- **Đóng góp đề xuất** (chưa được kiểm trên LLM):
  1. atlas tương tác K/V có dấu;
  2. mô hình bù sai số hữu hạn cùng giới hạn chiếu;
  3. chọn mã V có điều kiện trên định dạng cố định;
  4. codec nhân quả kèm đánh giá Pareto.
- **30 hướng nhắm đích** (plan dòng 46–47), chia 4 nhóm:
  - Cơ chế 1–10: tương tác có dấu, phân rã chính xác so với bậc một, chiếu so với head-local, entropy, margin, vị trí, xung đột GQA, tương quan kênh, attention thưa, dung lượng theo hạng.
  - Tổng quát hoá 11–18: khoảng cách nhân quả so với oracle, khoảng cách anchor, trôi query, đổi task, truy hồi xa, đổi ngôn ngữ, sink, dịch query student/teacher.
  - Thuật toán 19–26: coordinate descent rời rạc, ridge warm-start, các placebo, loss có chiếu, trọng anchor robust, fallback độ chính xác hỗn hợp, pre/post RoPE.
  - Hệ thống 27–30: cửa sổ seal, ngân sách probe, khấu hao encoder, parity kernel.
- **Bằng chứng tiền nghiệm** (toy CPU, 30 seed): ở 2-bit có tương quan, coupled thấp hơn separate 20.3%; ở chế độ độc lập, thấp hơn 23.0%. Lợi ích co lại khi query dịch chuyển (0.0896 so với 0.0986). **Không phải bằng chứng LLM** (plan §04). K01 đã tái lập chính xác các số này.

### 2.2 Claim sau audit K08 (thu hẹp)

Nguồn: `tracks/akv/state/novelty/K08_AUDIT.md` §1, §3.

**Không được claim** (đã có tiền lệ):
1. identity y' − y = a + b và số hạng chéo (OptR, Argus);
2. mục tiêu K/V chung trên đầu ra sau W_O (Argus);
3. thứ tự K rồi V (OptR);
4. ridge/least-squares refit V với K cố định (Attention Matching, KVSculpt);
5. chọn mã theo thống kê query, kể cả nhân quả (SQuat, QuantWM);
6. V phụ thuộc K đã tái tạo (AQUA-KV).

**Claim còn lại**:
- Tại thời điểm seal, theo từng instance, chọn **chỉ số mã V trên lưới và packing gốc**, có điều kiện trên **K đã lượng tử hoá cố định**.
- Mục tiêu là **tổng** sai số đầu ra (cố ý triệt tiêu qua số hạng chéo âm).
- Dùng **anchor là các query quá khứ, hoàn toàn nhân quả**, với **ngữ cảnh hybrid-cache đầy đủ**.
- Kèm phân tích chuyển giao nhân quả có thể bác bỏ.
- Kernel decode và bytes giữ nguyên.

Đây là tính mới về *tổ hợp/bối cảnh*. Bài báo phải dựa vào A05/A06.

### 2.3 Tiêu chí tiền đăng ký

Nguồn: `tracks/akv/state/PREREG.md`, `akv-prereg-v1`, đóng băng 2026-12-11.

| Gate | Tóm tắt |
|---|---|
| A01 | identity ≤ 1e-8, lattice/pack chính xác, seal-mask = cache gia tăng ≤ 1e-6, không dùng tương lai, Jacobian softmax ≤ ½ |
| A02 | ref vs sdpa: top-1 ≥ .99, \|ΔPPL\| ≤ .5%. Gia tăng vs mô phỏng: top-1 ≥ .99, \|ΔPPL\| ≤ .5%, parity 0. Residual ≤ R+B. Bytes = công thức. Sinh nhất quán ≥ .95. KIVI 4-bit PPL tăng ≤ 5%. Không vi phạm no-future |
| A03 | 2-bit: CI của E_joint/(E_K+E_V) − 1 loại 0 trên dev và mech, cùng dấu, \|mean\| ≥ .02 |
| A04 | với một m nào đó trong {8,16,32}: ridge ≥ 10% vs RTN và tìm kiếm rời rạc ≥ 5% vs RTN, CI lo > 0 |
| A05 | coupled vs đối chứng cùng lưới mạnh nhất {separate (OptR, quyết định), origkey, static joint calib}: ≥ 10%, CI lo > 0, bytes giống hệt |
| A06 | mech holdout: coupled nhân quả vs đối chứng nhân quả mạnh nhất ≥ 5%, CI lo > 0; p95 tăng ≤ 10%; placebo CI lo > 0 |
| A07 | PPL WikiText-2 val tăng ≤ 2% vs KIVI ở mọi T; macro top-1 giảm ≤ 1 pp; truy hồi gộp ≥ +2 pp; parity gia tăng |
| A09 | độ trễ decode tăng ≤ 10% vs KIVI (nếu không: NEEDS_REVIEW, không bao giờ tự PASS) |
| A10 | 3 seed đều có CI lo > 0, CI gộp lo > 0, 0 rò rỉ |

**11 sai lệch so với kế hoạch** (đều được ghi trong PREREG/RESEARCH_STATE, `tracks/akv/state/RESEARCH_STATE.md` dòng 26–37):
1. K03–K06 phân tích layer-local, metric pre-W_O;
2. T = 1024 cho mech;
3. K05 chỉ chạy 2-bit;
4. K05 dùng tài liệu dev mới;
5. anchor lịch sử lệch RoPE theo cấu tạo;
6. joint STE 32 bước Adam;
7. NEEDS_REVIEW không có trong schema;
8. KIVI/RTN là bản tự cài lại;
9. probe stride so với linspace;
10. "generic macro" = top-1 next-token;
11. K09T đo backend PyTorch tham chiếu.

**Addendum 2026-12-12 (A02/A07, làm rõ giao thức, giữ nguyên ngưỡng)**:
- Parity được so giữa cache gia tăng thật và **ngữ nghĩa tham chiếu chạy trên đúng lịch chunk đó (`simc`)**, nên q/k/v giống nhau từng bit.
- Phép so one-pass vẫn được ghi lại (`onepass_*`) như chẩn đoán độ nhạy, không dùng để gate.
- Pha parity chạy fp32, TF32 tắt.
- Ngưỡng áp cho mọi codec, kể cả rtn2.

### 2.4 Thí nghiệm hiện hành

**K01 (CPU): PASS, 22/22** (`tracks/akv/results/akv-k01/out/tests.json`):
- identity fp64 5.8e-16;
- seal-mask = incremental, sai khác 6.7e-16;
- mã sealed không đổi khi nhiễu tương lai;
- audit phát hiện được policy oracle;
- chuẩn phổ Jacobian softmax .472 ≤ ½;
- cận Lipschitz đúng;
- toy rerun khớp chính xác (|Δ| = 0).

**K02 lần 3 (Qwen2.5-0.5B, code eb7779f7b51d, 2026-12-12T10:03Z, wall 354 s, VRAM 3.38 GB): PASS** (`tracks/akv/results/akv-k02-m0/`):
- ref_top1 1.0, ref_rel_ppl 4.8e-7;
- inc_top1_min 1.0, inc_rel_ppl 0;
- sinh nhất quán 1.0;
- no-future: 0 vi phạm;
- bytes khớp, không giữ FP thừa.
- Mức tăng PPL ở 512/2048 token:

  | Codec | 512 | 2048 |
  |---|---|---|
  | kivi2 | +9.1% | +20.7% |
  | kivi3 | +0.70% | +1.52% |
  | kivi4 | +0.21% | +0.32% |
  | rtn2 (per-token) | ×114 | ×162 |
  | rtn3 | +2525% | +1921% |
  | rtn4 | +504% | +158% |

- Chẩn đoán one-pass vẫn được ghi: top-1 one-pass so với incremental thấp tới 0.159 (`k02_tf.jsonl`, `onepass_top1_agree_inc`).
- **Ý nghĩa:**
  - K theo kênh (KIVI) là bắt buộc. RTN theo token phá hủy mô hình.
  - KIVI 2-bit còn khoảng trống chất lượng lớn (9–21% PPL), đây là chỗ để AKV chứng minh giá trị ở K07.

### 2.5 Kết quả bị thay thế

1. **K02 lần 1, bf16** (`tracks/akv/results_superseded/akv-k02-m0-bf16parity/`, code 07748071d287, 2026-12-11T17:46Z): **FAIL** ở ref_top1, inc_top1, inc_rel_ppl, gen_consistency.

   | Metric | Giá trị |
   |---|---|
   | ref_top1 | **.978** |
   | inc_top1_min | .137 |
   | inc_rel_ppl_max | .216 |
   | gen_consistency | .777 |

   Nguyên nhân: nhiễu GEMM bf16 phụ thuộc shape. Sửa: chuyển pha parity sang fp32 (review 02:16Z trong `ops/state/events_anon.log`).
2. **K02 lần 2, fp32 one-pass** (`…-fp32onepass/`, code 6b2e55bd10f5, 02:46Z): **FAIL** ở inc_top1, inc_rel_ppl, gen_consistency.

   | Metric | Giá trị |
   |---|---|
   | ref_top1 | 1.0 (đã sửa) |
   | inc_top1_min | **.159** (từ rtn2, vốn hỗn loạn, NLL ≈ 7) |
   | inc_rel_ppl_max | .247 |
   | gen | .802 |

   Nguyên nhân: projection q/k/v trên chunk 96 token so với trên toàn chuỗi cho kết quả GEMM khác ở các bit cuối. Ở bit thấp, khác biệt đó lật mã. Mô hình bị lượng tử nặng thì nhạy với nhiễu đầu vào; khác biệt này *không* nói hai đường code cài codec khác nhau. Sửa: tham chiếu `simc` cùng addendum PREREG; ngưỡng giữ nguyên.

   Kết quả lần 3 PASS lúc 10:04Z (`ops/state/nodes.json`).

   **Bài học:** khi kiểm parity của codec lượng tử thấp, hai đường code phải nhận q/k/v **giống nhau từng bit**. Nếu không, phép đo là độ nhạy, không phải độ đúng.

### 2.6 Rủi ro

Nguồn: `K08_AUDIT.md` §5 và `RESEARCH_STATE.md`.
- Novelty dạng tổ hợp (Argus + Attention-Matching + SQuat/QuantWM).
- Lĩnh vực di chuyển nhanh: Argus v2 ra ngày 5/12/2026.
- ODM-KV mới đọc ở mức tóm tắt.
- Code của SQuat/KVLinC/AQUA-KV/NOVA-KV chưa được kiểm.
- Có thể hội tụ với hướng follow-up của Argus.
- Smoke trên mô hình tí hon vô nghĩa (attention gần đều).
- Phụ thuộc `AttentionInterface` của transformers ≥ 4.48.
- K07 8k: vòng seal ~250 khối/lớp. K09T decode từng token: chậm.

### 2.7 Kế hoạch và điều kiện dừng

- **Chuỗi tiếp theo** (`tracks/akv/state/NEXT_ACTIONS.md`): K03_Q (đang xếp hàng) → K04_Q (chọn m) → K05_Q → K06_Q.
  - Sau K06_Q: K07_Q (2k/8k) → K09R_Q ∥ K09T_Q → KG_Q.
  - K15_Q mở sau K04/K05/K06. K13_Q mở sau K05 + K06 + K08. K14_Q mở sau K03 + K04 + K05. K17_Q mở sau K03 + K04.
  - Họ L chạy sau K06_Q + K08.
- **Cây quyết định** (plan §09):
  - A05 FAIL → chỉ được một lần cứu solver (K04/K05).
  - A06 FAIL → chẩn đoán âm K14/K17 và K18 có giới hạn; không scale.
  - Novelty FAIL → dừng các lần chạy candidate.
  - Runtime FAIL nhưng độ chính xác tăng → báo cáo Pareto trung thực, chỉ một lần tối ưu.
  - **Không cải thiện trên 2 family → dừng claim chính.**
  - K08 §3: A05 không thắng separate/static-calib, hoặc A06 không giữ được với anchor nhân quả → pivot sang kết quả âm/nhân quả, hoặc dừng.
- **Bị chặn vì asset:** K10 (Qwen2.5-7B), K11 (Llama-3.1-8B), K12B (code chính thức), K16, K20.
- **Re-audit novelty** lúc bắt đầu K10/K11 và trước K21.

### 2.8 Bổ sung kiểm toán (mục còn thiếu so với nguồn)

**Từ kế hoạch gốc `handoff_v3.1/02_AKV/plan.md`:**
- **Cơ sở toán** (plan §01): y'−y = a + b với a = Vᵀ(p'−p), b = ΔVᵀp'; ‖y'−y‖² = ‖a‖² + ‖b‖² + 2⟨a,b⟩ (chính xác ở mọi bit-width). Với q cố định, sửa V tốt hơn keys-only khi và chỉ khi 2⟨a,b⟩ + ‖b‖² < 0. Giới hạn chiếu: ΔV* = −(P')⁺R (ridge: (P_Bᵀ P_B + λI)ΔV_B = −P_Bᵀ R) — chỉ là cận lạc quan trên anchor, không bảo đảm query tương lai. Cận Lipschitz: sai khác đầu ra ≤ (‖V'‖‖K'‖ + ‖V‖‖K‖)‖u−q‖/(2√d). K08 đã xác định các phần này **không** được claim.
- **Mục tiêu codec** (plan §02): L = mean_j‖y'_j−y_j‖² + λ·mean_i‖V'_i−V_i‖², λ ∈ {0, 0.01, 0.1}, bắt đầu λ=0. Solver: coordinate descent rời rạc, ΔL = 2t⟨P'_{:i}, E_{:c}⟩ + t²‖P'_{:i}‖², chỉ nhận bước giảm thật, 1–3 sweep.
- **Họ phương pháp thay thế A–F (chỉ sau chẩn đoán, plan §02):** A ridge liên tục → mã gần nhất → polish; B anchor lấy mẫu theo leverage; C objective chéo head GQA; D tóm tắt hạng thấp các query trước (tính bytes); E anchor minimax robust; F tìm mã K trước khi tinh V (biến thể riêng). Theo `RESEARCH_STATE.md`: A có arm `ridgepolish`; C chỉ có dạng chẩn đoán (K17: GQA within-group cross); gần D nhất là probe `stride`; B, E, F chưa thấy trong mô tả code **[suy từ RESEARCH_STATE, chưa đọc code]**.
- **Thiết kế nhân quả** (plan §03): B=32, R=128, chỉ dùng query đã quan sát trước seal, không giữ lịch sử FP sau seal, mọi probe state/metadata tính vào bytes; reset ở ranh giới tài liệu.
- **Mô hình và dữ liệu** (plan §06 + PREREG): M0 Qwen2.5-0.5B (K02), M1 Qwen2.5-1.5B (họ Q), M2 Llama-3.2-3B (`unsloth/Llama-3.2-3B`, họ L), M3 Qwen2.5-7B, M4 Llama-3.1-8B. Dev = C4 train shard 00000 sha%4==2 (48 tài liệu, T=1024) + 16 tài liệu tra cứu khoá–giá trị tổng hợp; mech holdout = C4 validation shard 00001 (128 tài liệu); shift = 64 tài liệu nửa sau thay bằng Wikipedia tiếng Đức / code / C4 khác. Benchmark cuối (K21): WikiText-2 test, LongBench, RULER 4k–32k.
- **Chi tiết A07/A10 trong PREREG** (bổ sung cho bảng §2.3): K07 shard 2k = 32 cửa sổ WikiText-2 **validation** + 16 tài liệu C4 dev + 48 câu truy hồi; shard 8k = 8 cửa sổ + 24 câu; truy hồi chấm exact-match teacher-forced; tăng trưởng allocator ≤ 1 MiB. K09R: mỗi seed 48 tài liệu mech mới (skip 256+48k) + 32 task truy hồi 2k. K09T: backend PyTorch tham chiếu, 1 warmup, 3 lần, prefill chunk 512, 64 token decode.
- **Định nghĩa PASS đợt 2** (PREREG): K13 = ma trận 2/3/4-bit hợp lệ (identity ≤ 1e-3, 0 rò rỉ), lưu cả biến thể FAIL; K14/K17 = chẩn đoán (PASS = đo hợp lệ, cho phép âm); K15 = hợp lệ, chọn `K15_<F>.anchor` = cấu hình causal/stride tốt nhất trên dev với CI lo > 0 so với RTN. K10/K11/K12B/K16/K20 = BLOCKED (thiếu asset/code chính thức).
- **Đợt 2 theo kế hoạch** (plan §08, ngân sách kế hoạch): K10/K11 scale 2/3-bit, 3 seed (22–45 GPU-h mỗi node); K12 baseline mạnh KIVI/KVQuant/CQ/AATC-OptR (18–40); K13 bit-width (15–35); K14 factorial (10–24; vẫn chạy làm bằng chứng âm nếu A06 FAIL); K15 anchor 8/16/32, residual 64/128/256 (12–25); K16 ngữ cảnh dài 8k–64k + đổi task (15–36); K17 GQA/post-W_O (8–18); K18 anchor robust/tail, chỉ khi K06 hoặc K16 lộ lỗi đuôi (8–18); K19 mixed precision, chỉ khi 2-bit đồng nhất không đạt Pareto (10–25); K20 serving packed batch 1/4/8 × 2k/8k/32k, 5 warmup + 30 lần (12–30); K21 benchmark khoá (15–35); K22 tái lập môi trường sạch (8–20); K23 atlas thất bại (2–6). Tổng đợt 1 51–120, đợt 2 ~177–402, toàn bộ ~228–522 GPU-h (+25% dự phòng).
- **Trigger điều kiện** (ORCHESTRATION §4): K18 lấy kết quả cuối của K06 làm trigger (không cần PASS); nếu K06 FAIL riêng vì đuôi ⇒ cứu có giới hạn rồi chạy lại K06/K07 trước scale. K19 mở khi K13 cho thấy Pareto 2-bit đồng nhất thất bại + K08. K06 FAIL vì lý do khác đuôi ⇒ K14/K17 vẫn chạy xong làm chẩn đoán nhưng không scale.
- **Danh mục 13 công trình trong plan §05**: KIVI, KVQuant, Coupled Quantization, Cache Me If You Must (AQUA-KV), KVTuner, OptR, NOVA-KV (Spend Bits Where Queries Look), AATC, ReadKV, Runtime-Certified Bounded-Error Attention, RefineKV, KV-COBRA, ODM-KV. Toàn bộ đã có trong K08 (§4.1 dưới).
- **Toy bổ sung** (plan §04): 2-bit tương quan, held-out: RTN .018215, separate .014422, coupled .011500; độc lập: separate .011277, coupled .008686; query dịch chuyển: RTN .097204, separate .098580, coupled .089575 (separate còn **tệ hơn** RTN khi query dịch). 30/30 seed tương quan thắng RTN (không phải claim ý nghĩa thống kê ở mức mô hình).

**Từ `tracks/akv/state/RESEARCH_STATE.md`:** code `code/akv/` gồm `quant.py`, `attn.py`, `model_io.py` (AttentionInterface "akv": ref/trace/sim/inc; `StreamCache` giữ mã packed + metadata fp16 + residual FP, bỏ bản gốc khi seal), `stream.py` (arm rtn/separate/origkey/coupled/shuffled/joint-STE/ridge/ridgepolish + static clip; probe causal/oracle/random/historical), `solver.py`, `nodes.py`. Probe `stride` giảm probe state ~8× ở m=16, R=128. Parity incremental vs simulation ~1e-6 (unit test). **Tệp này còn ghi "no LLM results yet" — lỗi thời** (xem §6.2 mục 6).

**Trạng thái K03_Q:** 3 shard `akv-k03-q-b{2,3,4}` đẩy 10:04:08–10:04:16Z lên k08/k13/k09, vẫn QUEUED ở lần ghi state cuối (10:49Z). Chưa có kết quả nào cho A03.

---

## 3. Track REQ — Route-Exchange Quantization (MoE)

### 3.1 Giả thuyết (H1–H7) và tiêu chí loại bỏ

Nguồn: `handoff_v3.1/03_REQ/plan.md` §1, §2, §4.

**Luận đề.** Một chuyên gia không phải biểu diễn duy nhất. Tập các hỗn hợp chuyên gia đã lượng tử hoá mà route có thể với tới có thể chứa xấp xỉ tốt hơn route gốc. Ba câu hỏi tách biệt:
- hình học (tồn tại);
- khả năng học (router rẻ, token chưa thấy);
- chi phí hệ thống.

**Phân rã.** D_native − D_swap = (D_native − D_weight) + (D_weight − D_swap).
- Số hạng đầu: tái cân bằng trọng số route.
- Số hạng sau: **trao đổi thành viên** cùng k.
- Exchange = 0 bác bỏ cơ chế trung tâm cho setting đó.

**Các giả thuyết:**
- **H1** (R03): exchange gap ≥ 5% MSE native, CI dương, có ở **cả hai** pilot.
- **H2** (R05): student phục hồi ≥ 20% dung lượng exchange của oracle, và MSE tốt hơn ≥ 3% so với baseline router mạnh nhất cùng ngân sách. Toy cho thấy chuyển giao sang student ~0.
- **H3** (R06): chuyển giao nhân quả free-run (suffix KL/NLL).
- **H4**: parity k và bytes. Excess NLL giảm ≥ 5% (mục tiêu 10%). Dev giảm ≤ 1 pp.
- **H5**: tải max/mean tăng ≤ 10%, không có drop mới.
- **H6**: hiệu ứng mạnh nhất khi khoảng cách tới tập khả thi nhỏ và gap học được.
- **H7**: W2 có thể lợi hơn nhưng solver sụp; W4 chạm trần.

**Tiêu chí loại bỏ (kill criteria):**
- có công trình tương đương;
- **H1 fail trên cả hai pilot**;
- H2 fail sau một phương án thay thế (pairwise ranking);
- NLL nhân quả xấu đi;
- cần thêm chuyên gia lúc inference;
- tải tập trung hoặc ngân sách tài nguyên không công bằng.

Không bao giờ gọi lợi ích chỉ có ở oracle là cải thiện thực tế.

### 3.2 Claim sau R03N (thu hẹp, có điều kiện)

Nguồn: `R03N_AUDIT.md` §4.

**Không được claim là mới:**
- route change lành tính hay có lợi;
- hiệu chỉnh lại router sau lượng tử hoá;
- rời router FP;
- thay chuyên gia ở k cố định;
- headroom của oracle routing.

**Chỉ hai claim bảo vệ được:**
1. phân rã exchange/reweight đo trên MoE lượng tử thật;
2. chưng cất nhãn oracle **thắng** GEMQ-style LM-CE router FT, Router-KD và direct output matching ở **cùng ngân sách**.

**Cờ rủi ro:** arXiv 2612.13752 cho thấy headroom sửa router ở INT3 gần 0, nên W3 có thể nằm trong vùng không có headroom.

### 3.3 Tiền đăng ký

Nguồn: `tracks/req/state/PREREG.md`, `REQ-PREREG-v1`, viết 2026-12-11 trước mọi lần chạy GPU.

- **Lưới:** W3A16, g128, chỉ các chuyên gia được route. Quantizer chính (RTN hay GPTQ) **chỉ chọn theo NLL dev ở R02 rồi khoá** (`R02_<F>.quant`).
- **Rủi ro headroom W3 được đăng ký trước:** không đổi bit-width sau khi thấy kết quả W3.
- **Ngưỡng:**
  - R02: hook parity ≤ 1e-3; lỗi khối REQ ≤ 1e-2; route khớp ≥ .999.
  - H1: ≥ 5%, 3 seed, ≥ 4/6 lớp có CI dương, KKT ≤ 1e-6.
  - H2: recovery ≥ .20, MSE ≥ 3%.
  - H3: độ chính xác giảm ≤ 1%.
  - H4 và H5 như §3.1.
  - Bootstrap theo tài liệu, 2000 lần, Holm.
- **Định nghĩa:**
  - Dữ liệu C4: calib 256, dev 128, mech 128 tài liệu × 512 token cho mỗi seed.
  - 8192 token/lớp, phân tầng theo quartile margin × tercile top-1. Ước lượng Horvitz–Thompson.
  - 6 lớp = linspace(0, n_moe − 1, 6).
  - Gain g gốc cố định (OLMoE/Qwen1.5-MoE dùng `norm_topk_prob = false`).
  - Trừ shared expert.
- **Addendum A (2026-12-11, trước mọi R07/R08/R09/R14; không đổi ngưỡng v1):**
  - định nghĩa R07 (tải, OOD, 5 task zero-shot validation);
  - R08 (3 seed, cấu hình đóng băng);
  - R09 (fold, parity ≥ .999, k chính xác);
  - R14 (ablation oracle từ trace R03);
  - R13 (W2/W4, không gộp với W3);
  - R15 (ngân sách trace 2k/32k).
- **Trigger:** R18 = R05 FAIL nhưng dung lượng exchange có CI > 0. R19 = R07 FAIL vì tải trong khi R06 PASS.

### 3.4 Thí nghiệm đã chạy

**R01 (CPU): PASS** (`tracks/req/results/req-r01/`):
- Tái lập toy với |Δ| tối đa 4.2e-17.
- Exchange increment theo tương quan 0 / .5 / .9: **3.03% / 6.91% / 19.31%**.
- Phần reweight: 11.5% / 12.3% / 12.5%.
- QP tổng quát k bằng vét cạn; KKT 4.2e-14.
- Các trường hợp suy biến, packing W2/W3/W4, gain gốc (trung bình .427) đều đúng.
- Toy student chuyển giao âm (0% / 0% / 0.21%), giữ làm hồ sơ.

**R02_O (OLMoE-1B-7B-0924, rev 6d84c485…; E = 64, k = 8, 16 lớp MoE, `norm_topk_prob = false`): PASS** (`req-r02-o/out/r02_summary.json`, `arch.json`):
- hook parity 0.0;
- lỗi khối tối đa .0041;
- route khớp (trừ 116 điểm hoà) 1.0;
- FP NLL 2.645;
- **RTN dev NLL 2.822 < GPTQ 2.917** ⇒ chọn `rtn`;
- nén ×3.97 (3.49 GB so với 13.84 GB);
- VRAM 52.6 GB; oracle .62 s/1k token;
- `logits_rel_err_req_vs_native` .085 (ghi nhận, không gate).

**R03_O lần chạy GPTQ (3 seed 17/29/43, setting qprefix; INVALID từ 10:39Z vì sai quantizer đã khoá): FAIL ở H1** (gate tính lại, khớp `tracks/req/state/evidence/R03_O.json`):
- exchange_frac gộp **.0320**, CI [.0310, .0333], **< .05**.
- Mọi điều kiện khác đều đạt:
  - mỗi seed dương: .0338 [.0325, .0353], .0305 [.0282, .0334], .0317 [.0301, .0337];
  - 6/6 lớp có CI dương;
  - 0 vi phạm nesting;
  - KKT 1.5e-9.

Bảng theo lớp, trung bình 3 seed, đọc từ `tracks/req/results_superseded/req-r03-o-s*-gptq-race/out/r03_summary.json` (thư mục đã đổi chỗ lúc 10:40Z; **toàn bộ §3.4 về R03_O là lần chạy GPTQ, nay là INVALID về giao thức, chỉ còn giá trị chẩn đoán**):

| Lớp | Setting | Reweight (D_n − D_w)/D_n | **Exchange** (D_w − D_s)/D_n | Pool k+2 | FP-route replay | Swap rate của oracle | D_native/năng lượng teacher |
|---|---|---|---|---|---|---|---|
| 0 | qprefix (= clean) | .051 | .0011 | .052 | .000 | .009 | .051 |
| 3 | qprefix | **.434** | .0333 | .464 | .113 | .460 | .064 |
| 6 | qprefix | .179 | **.0508** | .225 | .154 | .485 | .172 |
| 9 | qprefix | .160 | .0425 | .199 | .148 | .420 | .096 |
| 12 | qprefix | .092 | .0352 | .125 | .075 | .398 | .134 |
| 15 | qprefix | .137 | .0290 | .164 | .097 | .437 | .074 |
| 3–15 | clean | .039–.048 | .0014–.0033 | | ≈ 0 | .012–.019 | |

Nhận xét (mô tả):
1. Phần **tái cân bằng trọng số chiếm ưu thế**: 9–43% (seed 17: 9–36%). Phần trao đổi thành viên chỉ 3–5%. Theo R03N, phần trọng số không có tính mới (GEMQ/OPERA-like).
2. Oracle swap ~40–49% token nhưng mỗi lần swap được rất ít.
3. Trên clean-h, mọi thứ gần 0. Headroom chỉ xuất hiện khi có prefix lượng tử: lỗi tích luỹ từ các lớp trước tạo ra cơ hội.
4. Lớp 6 đạt đúng ~5%, các lớp khác thấp hơn.
5. Audit của coordinator kết luận không có bug (review 03:52Z trong `ops/state/events_anon.log`).

### 3.5 Quyết định sau FAIL

- Chủ dự án duyệt chạy **R02_Q/R03_Q (Qwen1.5-MoE-A2.7B)** làm phép thử H1 trên họ thứ hai, với cùng ngưỡng (`ops/start_qtri.sh`: `QTRI_FORCE="REQ/R02_Q REQ/R03_Q"`). Thông thường R02_Q phải chờ R06_O + R03N (`PRIORITY_ALL.csv`).
- **FAIL trên cả hai pilot ⇒ REQ bị loại** (kill criterion, plan §4).
- R02_Q: đẩy lần đầu 03:53Z, đến 10:00Z đã đẩy **10 lần** (9 lần queue-timeout hoặc spread-move), vẫn QUEUED (`ops/state/events_anon.log`, `/tmp/qtri_work/state.json`).
- Hậu duệ R04_O–RG_O bị chặn **cho tới 10:40Z**; sau khi lần chạy GPTQ bị huỷ hiệu lực, chúng trở lại PENDING chờ R03_O-RTN. R14_O (chẩn đoán CPU từ trace R03) về kỹ thuật khả thi trên trace, nhưng theo DAG cần R03 + R04.
- Vì vậy luật "FAIL trên cả hai pilot" hiện **chưa có pilot nào FAIL hợp lệ**: cần kết quả R03_O-RTN và R03_Q.

### 3.6 PHÁT HIỆN MỚI F-REQ-1: R03_O chạy sai quantizer đã khoá (race trong orchestrator). ĐÃ XỬ LÝ lúc 10:40Z (xem cuối mục)

- **Bằng chứng:**
  - `tracks/req/state/selections.json` = `{"R02_O.quant": "rtn"}`, ghi lúc gate R02_O (02:41:54Z, commit `b5753f2`).
  - `tracks/req/results_superseded/req-r03-o-s{17,29,43}-gptq-race/out/meta.json` (trước 10:40Z nằm ở `tracks/req/results/req-r03-o-s*`) có `cfg.quant = "gptq"`, và `quant.json` có `"method": "gptq"`.
  - `ops/releases/req/code/jobs.py` dòng 20: `q = sel.get(f"R02_{f}.quant", "gptq")`, tức mặc định là gptq.
- **Cơ chế** (`ops/qtri.py`, hàm `cycle`, khoảng dòng 660–720):
  1. Bước 1 dựng `plan` (cfg) từ selections **cũ**.
  2. Bước 2 chạy gate R02 và ghi selection mới.
  3. Bước 3 kiểm `needs` bằng selections **mới** (dòng 716) nhưng đẩy job với cfg **cũ**.
  4. Theo `events_anon.log`: GATE R02_O lúc 02:41:54, PUSH R03_O lúc 02:42:27, cùng một vòng.
- **Hệ quả:**
  - H1 được đo trên mã **GPTQ W3**, không phải quantizer chính đã khoá (RTN).
  - PREREG dòng 9 yêu cầu quantizer chính "chosen on R02 dev NLL only and then frozen".
  - Audit "no bug" đã bỏ sót điểm này.
  - FAIL hiện tại là kết quả hợp lệ *cho GPTQ W3*. Nó chưa phải phép thử H1 theo đúng giao thức.
- **Cùng nguy cơ:** R03_Q (cần `R02_Q.quant`), AKV K05_Q (cần `K04_Q.m`, mặc định 16), CDQ E06/E07/E08 (cần `E05.lambda_D`, `E05.objective`, `E07.solver`) đều có thể bị đẩy với cfg mặc định hoặc rỗng trong cùng vòng gate.
- **Đề xuất** (chờ chủ dự án duyệt; tài liệu này không sửa code):
  - (a) Sửa `cycle()` để dựng lại plan sau bước gate, hoặc bỏ qua job vừa được mở khoá trong vòng đó.
  - (b) Chạy lại R03_O với `rtn`: 3 shard, mỗi shard 8–16 phút thực. Coi bản GPTQ là kết quả phụ.
  - (c) Hoặc viết addendum giải thích. Lựa chọn (b) sạch hơn.
  - Phải sửa (a) **trước khi** R02_Q PASS, nếu không R03_Q sẽ lặp lại lỗi.
- **Kết quả xử lý (10:39–10:40Z):** (a) đã làm — `ops/qtri.py` bước 2b dựng lại cfg của track vừa gate trước dispatch (commit `d23fdfb`); (b) đã làm — 3 shard RTN đẩy lại; bản GPTQ lưu ở `results_superseded/*-gptq-race`. Chưa có unit test riêng cho race này trong `ops/test_qtri_policy.py` (7 test, không test nào về selection/cfg — kiểm bằng grep) ⇒ nên bổ sung. Đối chiếu của điều phối viên: mọi kernel đã đẩy khác đều khớp `jobs.py` hiện tại (AKV K03_Q, CDQ E05/E05-v2).
- **Diễn giải phụ của dữ liệu GPTQ (mô tả):** exchange ~3.2% ở W3 GPTQ phù hợp với cờ rủi ro của R03N (arXiv 2612.13752: headroom sửa router gần 0 ở INT3/INT4). Với RTN (dev NLL 2.822, **thấp hơn** GPTQ-reimpl 2.917; FP 2.645) mức hỏng khác nên headroom có thể khác — chưa biết. Bản thân việc GPTQ-reimpl tệ hơn RTN trên OLMoE là một phát hiện âm phụ (khả năng do Hessian lấy từ prefix FP, xem §3.7) **[giả thuyết, chưa kiểm]**.

### 3.7 Rủi ro

- H2 là gate quyết định và rủi ro cao (toy student ~0).
- GPTQ dùng Hessian từ prefix FP, không phải đầu vào đã lượng tử tuần tự (sai lệch có ghi trong `RESEARCH_STATE.md`).
- Metric chiếu/Jacobian (R04) chưa chạy.
- Rủi ro headroom ở W3 đã thành hiện thực trên họ O.
- R03N chưa đọc đầy đủ: SRA-MoE, MENDS-MoE, Route-Consistent Adaptation, 2612.12529 full text, appendix GEMQ.

### 3.8 Kế hoạch

- **Ưu tiên:**
  - ~~quyết định F-REQ-1~~ — đã xử lý 10:40Z; việc còn lại: gate R03_O-RTN khi 3 shard xong (lưu `R03_O.json` bản GPTQ trước khi gate);
  - nếu R03_O-RTN PASS H1: R04_O → R05_O → R06_O → (R07_O ∥ R09_O) → R08_O → RG_O như DAG gốc; R02_Q chạy song song (QTRI_FORCE);
  - R02_Q → R03_Q (3 seed).
- **Nếu R03_Q PASS H1:** chuỗi Q gồm R04_Q → R05_Q (H2; R18 nếu FAIL mà vẫn có dung lượng) → R06_Q → R07_Q ∥ R09_Q → R08_Q → RG_Q.
- **Nếu R03_Q FAIL (và R03_O vẫn FAIL sau khi chạy lại với RTN):** dừng REQ theo kill criterion. Có thể viết bài phân tích (atlas reweight vs exchange) chỉ khi đánh giá novelty độc lập so với OPERA/"What to Protect" (plan §4).
- **Chưa code:** R12B/R12, R17, R10/R11, R16, R20+.
- **Chưa có asset:** Qwen3-30B-A3B, Mixtral (cần kiểm tra smoke bộ nhớ, plan §7).
- **Re-audit novelty** (R03N-v2) trước RFREEZE, có OpenReview.

### 3.9 Bổ sung kiểm toán (mục còn thiếu so với nguồn)

**Từ kế hoạch gốc `handoff_v3.1/03_REQ/plan.md`:**
- **Thuật toán ứng viên** (plan §3): (1) checkpoint PTQ khớp (RTN + GPTQ-style), chọn một lưới trên dev rồi đóng băng mã; (2) trên token mẫu lưu h, đầu ra teacher, logit router, top-m đầu ra chuyên gia lượng tử; sinh oracle reweight-only và one-swap; (3) router hiệu chỉnh affine r'(h) = r(h) + ΔW h (+Δb nếu có), init 0, mục tiêu CE(p_oracle, softmax(r'/T)) + λ‖ΔW‖² + μ·KL(tải); T ∈ {0.7, 1, 2}, λ ∈ {1e-5, 1e-3}, μ ∈ {0, 0.1}, tối đa 6 cấu hình chọn theo tầng; nếu không ổn định ⇒ loss xếp hạng cặp (pairwise ranking); (4) router so sánh bắt buộc huấn luyện trực tiếp trên đầu ra teacher; (5) hiệu chuẩn tiến dần trên trạng thái prefix của student, **fold ΔW vào router BF16**, kiểm parity định tuyến; (6) đánh giá cùng k, cùng bytes. PREREG cố định đúng 5 cấu hình/arm (T ∈ {1, .7, 2} → λ 1e-3 → μ .1), AdamW lr 5e-4, batch 256, ≤ 1500 cập nhật/lớp.
- **Hình học** (plan §2): pool P = top m = min(E, k+4) logit (k+2 và toàn bộ chuyên gia chỉ là độ nhạy); N₁ = các tập k phần tử khác S0 tối đa 1 phần tử (≤ 1 + k(m−k) tập); D_swap ≤ D_weight ≤ D_native (lồng nhau); chứng chỉ hình học: khoảng cách tới bao lồi có cận dưới qua hướng tách; với k=2 có nghiệm đóng theo đoạn. Đây là phát biểu oracle, không suy ra lợi ích downstream.
- **H4 đầy đủ** (plan §4 + PREREG): giảm excess NLL ≥ 5% (mục tiêu 10%) với CI dương, dev accuracy giảm ≤ 1 pp; **nếu mẫu số excess NLL ≤ 0.005 nats/token thì dùng mức tuyệt đối: cải thiện ≥ 0.002 nats/token, CI dương**.
- **H2 — danh sách baseline triển khai được** (PREREG): native, imitation, imitation_opera, reweight, direct, placebo, shuffled, noise; recovery tính so với reweight-only đã huấn luyện; oracle (FP-route replay, binary replay, D_weight, D_swap) chỉ báo cáo, không phải baseline. Năng lực exchange có CI loại 0 là điều kiện cần (nếu không: FAIL, không trigger R18).
- **Mô hình** (plan §7): Pilot O OLMoE-1B-7B-0924; Pilot Q Qwen1.5-MoE-A2.7B; Scale Q Qwen3-30B-A3B-Base (~60 GB BF16); Transfer M Mixtral-8x7B-v0.1 (~94 GB BF16, không giả định vừa 96 GB cho teacher+student — cần layer streaming/offload, batch 1; nếu không được thì dùng OLMoE full-depth (R11) làm family phụ và ghi giới hạn scale). OOD dev: SlimPajama code / không phải tiếng Anh (PREREG Addendum A: codeparrot, wikipedia vi/de). Benchmark cuối: WikiText-2 test, C4 validation, HellaSwag, ARC-C, PIQA, WinoGrande, (MMLU 5-shot chỉ nếu khai báo trước freeze).
- **Ngân sách kế hoạch** (plan §7, `KE_HOACH_HAI_DOT.md`): đợt 1 (9 nhóm R01–R09, 20 node) 72–160 GPU-h; đợt 2 (14 nhóm R10–R23, 33 node) 220–480; tổng 292–640 GPU-h; R10/R11 30–85 GPU-h mỗi node; giữ 15% cho retry/tái lập. Thực đo: R02_O 432 s; R03 (GPTQ) 479–944 s mỗi seed, VRAM 51.5 GB.
- **Đợt 2 theo kế hoạch** (plan §9, `GATE_DOT_1_TO_DOT_2.csv`): R10 scale Qwen (1 seed smoke rồi 3 seed); R11 OLMoE full-depth; R11M0 smoke Mixtral (bộ nhớ/capacity/transfer) → R11M; R12B chuẩn bị baseline sau R02, R12 so sánh RTN/GPTQ/AWQ/MoEQuant/GEMQ/OPERA/MENDS cùng bytes/token/FLOPs; R13 W2/W4 (1 seed screen rồi 3 seed cho bit hứa hẹn); R14 ablation oracle (fixed support / one-swap / toàn pool, QP chính xác vs xấp xỉ, m = k+2/k+4); R15 đường cong học 2k/8k/32k; R16 OOD dev; R17 cơ chế nhân quả (can thiệp trọng số vs thành viên, đo suffix KL; trả lời tiền lệ routing-repair 2612.12529), R17S; R18/R19 cứu có điều kiện (**tối đa một lần cứu mỗi family**, phiên bản bất biến mới, chạy lại hậu duệ; cứu PASS không tự biến R05/R07 thành PASS); R20 phần cứng (20 warmup + 100 lần, batch 1/4/16 × context 512/2048/8192; không có kernel ⇒ BLOCKED, chỉ báo cáo độ chính xác); R21 benchmark khoá sau RFREEZE; R22 tái lập; R23 báo cáo bằng chứng (kể cả âm tính). RALL cần cả hai gate local + scale + so sánh mạnh.
- **Đường dự phòng** (plan §11, chưa có ở trên): **Backup A** — bài khám phá chỉ về hình học nếu capacity oracle và novelty riêng được xác nhận nhưng transfer thất bại; **Backup B** — student xếp hạng có ràng buộc, chỉ sau trigger R18; **Backup C** — target offline có ràng buộc tải, chỉ sau trigger R19. Không chạy biến thể suy đoán thành sweep độc lập.
- **Ngân hàng 30 ý tưởng** (plan §11; là probe/biến thể, không phải 30 đóng góp): full-pool upper bound, one- vs two-swap, sàn trọng số dương, ràng buộc gain gốc, metric suffix chiếu, độ tương tự góc đầu ra chuyên gia, hạng hiệu dụng bao lồi, phân tầng margin thấp, entropy nhãn oracle, gap train–test oracle, student pairwise ranking, nhãn trọng số gain, đối chứng output trực tiếp, oracle reweight-only, nhãn xáo, swap ngẫu nhiên, cân bằng sử dụng chuyên gia, overlap route vs chất lượng, hiệu quả mẫu trace, prefix teacher sạch vs lượng tử, huấn luyện lớp tuần tự vs độc lập, chẩn đoán bỏ shared expert, sửa norm downstream, độ nhạy bit-width router, gap oracle theo domain, lỗi chuyên gia hiếm, lệch calib, tương tác lượng tử toàn mô hình, occupancy kernel, bytes packed thực. **Chưa ý nào được kiểm trên LLM** ngoài reweight-only/random swap/clean-vs-qprefix (đo trong R03, lần chạy GPTQ INVALID).
- **Câu chuyện bài báo dự kiến** (plan §12): tiêu đề làm việc "Quantization Changes the Feasible Computation…"; Claim 1 (R03/R04/R14), Claim 2 (R05/R06/R08/R15), Claim 3 (R10–R13/R16/R20–R22). Gỡ claim khi thiếu bằng chứng.

**Từ `tracks/req/state/RESEARCH_STATE.md`:** oracle QP simplex chính xác (FISTA warm start + active-set vector hoá, CPU fp64), RTN và GPTQ-style tự cài (sai số theo cột, batch theo chuyên gia), adapter MoE kiểm tra runtime, `router.py` có các target imitation / OPERA-masked / reweight / swap / placebo / shuffled-in-margin-bin. **R12B và R17 chưa code.** Tệp này vẫn ghi "No GPU/LLM result exists yet" — **lỗi thời**.

**Danh mục R03N cần bổ sung vào plan §6** (`R03N_AUDIT.md` §6): Router KD (2603.02217), What-to-Protect (2612.13752), route-flip study (2608.11212 — làm trên chính OLMoE: lật route có lợi/hại **không dự đoán được** từ thống kê router ⇒ rủi ro trực tiếp cho H2), SRA-MoE, Route-Consistent Adaptation, EAC-MoE, ProQuant, MoE-Spec, kNN-MoE, BuddyMoE/cache-conditional routing, EEP.

---

## 4. Novelty audits (cả ba: PASS sơ bộ, claim thu hẹp)

| Audit | File | Kết luận | Đối chứng bắt buộc |
|---|---|---|---|
| CN (CDQ) | `tracks/cdq/state/novelty/CN_AUDIT.md` | Không có phương pháp tương đương. C1 (input cặp) không mới. Gần nhất: CFQ, Fair-GPTQ, FINE/LGP, CDQuant, Vulnerability Window | (1) λD = 0 cùng solver (CoD/CF-PTQ); (2) diag-matched; (3) differential-Hessian GPTQ (Fair-GPTQ dạng preservation) + biến thể invariance; (4) shuffled/random/dense all-pairs; (5) JVP hướng edit + LGP; (6) QDPO + L_margin-only; (7) nuisance-only invariance; (8) đối chứng nội dung calib (endpoints làm calib GPTQ, DPQ, on-policy); (9) YAQA/GuidedQuant/LFQ; (10) path C so với CFQ; (11) E03/E04 so với null matched-perturbation và margin-only predictor. **Có thể đổi tên** (trùng CDQuant) |
| K08 (AKV) | `tracks/akv/state/novelty/K08_AUDIT.md` | Hơn 40 công trình, không tương đương với claim còn lại (§2.2). Nếu claim identity, cross-term, joint objective, K→V hoặc ridge bound ⇒ FAIL | (1) RTN cùng lưới; (2) **separate solver OptR-style cùng compute (quyết định)**; (3) static joint calib (Argus/WKVQuant); (4) origkey, shuffled, random anchor, oracle (chỉ chẩn đoán); (5) ridge bound + ridge→nearest→polish; (6) joint STE; (7) SQuat-K, QuantWM-QSAC, SQuat-K + AKV-V; (8) OptR + stacking, KVLinC; (9) KIVI/KVQuant/CQ (+NOVA-KV/AQUA-KV/Argus nếu có code) |
| R03N (REQ) | `tracks/req/state/novelty/R03N_AUDIT.md` | Không tương đương; tính mới hẹp (GEMQ, Router-KD, "What to Protect", OPERA/SRA, route-flip study) | (1) **GEMQ-style router LM-CE FT** (đầy đủ + ΔW khớp tham số); (2) **Router-KD**; (3) direct block output; (4) teacher-route imitation + OPERA masked; (5) FP-route replay + oracle replay nhị phân + placebo trên mô hình không lượng tử; (6) nhiễu cùng chuẩn / swap ngẫu nhiên cùng tỉ lệ / nhãn xáo trong bin / reweight-only; (7) AUC so với margin-only; (8) tỉ lệ đổi route, drift lớp sau, tải; (9) tuỳ chọn: greedy-subset oracle, kNN student |

Cả ba audit:
- là audit tại bàn: khoảng 20–40 truy vấn, chỉ kiểm code của một vài repo, không đọc được OpenReview (bot wall);
- phải chạy lại trước khi freeze và trước khi nộp (CFREEZE / K10–K11 và K21 / RFREEZE).

Review của orchestrator lúc 2026-12-11T17:02–17:04Z được ghi trong `ops/state/nodes.json` (trường `review.reason`) và `ops/state/events_anon.log`.

### 4.1 Danh mục đầy đủ công trình đã sàng lọc (bổ sung kiểm toán)

- **CN (`CN_AUDIT.md` §3, 23 dòng; độ sâu F = đọc đủ, C = đọc code, A = tóm tắt):** (1) CFQ — Counterfactual-Faithful Quantization (2605.17160); (2) Fair-GPTQ (2509.15206); (3) FINE/LGP (2605.08894); (4) Jacobian matching (Srinivas & Fleuret 2018) + Sobolev training; (5) "What Mechanisms Does KD Distill?"; (6) QDPO (ACL 2024); (7) RKD + biến thể CKA/GRACE; (8) CL-Calib (CVPR 2024); (9) CoD (2510.21631); (10) CofFeQA (2610.12837); (11) DIITO / interchange intervention; (12) CR-QAT (2402.13497); (13) Counterfactual Logit Pairing; (14) CAQ/AAQ (2511.07842); (15) LFQ (ICML 2026); (16) Cross-Layer Error Compensation (2607.14630); (17) YAQA; (18) GuidedQuant; (19) DPQ (Findings EMNLP 2026); (20) OnQ / AYOT / calibration on-policy; (21) CDQuant (NeurIPS 2024); (22) Vulnerability Window (2611.27155) + null matched-perturbation (2611.22186); (23) các công trình khác không tương đương (Concrete Score Distillation…). Rủi ro còn lại CN §6: R1 tìm kiếm chưa đầy đủ (~35 truy vấn, OpenReview ICLR 2027 nông); R2 YAQA/GuidedQuant/LFQ/G²PTQ/DPQ/CL-Calib chỉ đọc tóm tắt; R3 chỉ đọc code CFQ (FINE/CoD/OnQ chưa đọc, GitHub API bị chặn); R4 công trình đồng thời 2026 dày đặc; R5–R7 như §1.6.
- **K08 (`K08_AUDIT.md` §2):** *2a đe doạ gần nhất (đọc đủ):* Argus (2611.10511 v2, 5/12/2026, có code), OptR (2608.02691, có code), Attention Matching (ICML 2026, có code), KVSculpt, SQuat (COLM 2025), QuantWM, AATC, NOVA-KV, KVLinC, AQUA-KV (ICML 2025), ReadKV, Coupled Quantization (NeurIPS 2024). *2b khác (tóm tắt):* KIVI, KVQuant, QJL, PolarQuant, TurboQuant, ZipCache, GEAR, IntactKV, SKVQ, WKVQuant, QServe/QoQ, MiKV, CommVQ, Lexico, QuaRot/SpinQuant, STaMP, KVTuner, ODM-KV (NeurIPS 2026, chỉ tóm tắt), OSCAR, WUSH-KV, SPECTRA, HeadQ (đã rút), Quantized Keys Steal Attention, RefineKV, KV-COBRA, Runtime-Certified Bounded-Error, Local Affine Quantization (2612.03029, 2/12/2026), SAW-INT4 (báo cáo Hessian-aware calib lợi ích biên), AnTKV (tránh trùng tên "anchor"), CriticalKV/CAOTE. Rủi ro thêm: một số trang HTML chỉ đọc 100k ký tự đầu (AATC, NOVA-KV, SQuat, ReadKV, Argus, AQUA-KV, AM) — phụ lục có thể chứa biến thể V có điều kiện; ý tưởng chưa công bố trong repo của chủ dự án không được xem (clean-room) nên tính khác biệt với chúng **chưa biết**.
- **R03N (`R03N_AUDIT.md` §3, 24 dòng):** GEMQ (ICML 2026, có code), Router KD (2603.02217), What to Protect (2612.13752; ngày đăng không chắc), OPERA-MoE / SRA-MoE, MENDS-MoE / DREAM-MoE, VSRAQ, EAQuant, EAC-MoE, MoEQuant, ProQuant, Route-Consistent Adaptation (chỉ landing page), Do MoE Transformers Repair Routing Errors? (2612.12529), Route-flip study (2608.11212, trên OLMoE), MoE-Spec, kNN-MoE, NAEE, Reconstruction-Optimized Expert Pruning, EEP, MC-SMoE/HC-SMoE/MoE-Pruner, BuddyMoE/cache-conditional/CECAR (thay chuyên gia ở k cố định), R2-T2/Rewiring Experts on the Fly, MC-MoE/MxMoE/Q-Strata/QuantMoE-Bench/RTAQ, MoQE/QMoE/DeepSpeed-MoE/GPTQ/AWQ, Training-Free Halving of Activated Experts (2609.04575).

---

## 5. Vận hành và hạ tầng: phát hiện (dương và âm) và quy tắc mới

### 5.1 Kiến trúc

- `ops/qtri.py` là orchestrator hướng sự kiện, đọc DAG + chính sách ưu tiên V3.1.
- Token chỉ lấy qua biến môi trường `QTRI_ACC`; mọi bản sao trong repo dùng alias `kNN`.
- Chỉ dùng RTX PRO 6000, mỗi tài khoản 2 GPU + 5 CPU.
- Asset là kernel PRIVATE riêng cho từng tài khoản.
- Code chỉ được release snapshot (`ops/releases/<t>/RELEASE.json`) khi pytest pass.

| Track | Release hash | Thời điểm |
|---|---|---|
| AKV | eb7779f7b51d | 03:52Z |
| CDQ | e6ef03166ed0 | 09:00Z |
| REQ | 2b45de8291fa | 2026-12-11 17:52Z |

### 5.2 Phát hiện (theo thứ tự thời gian)

| ID | Phát hiện | Bằng chứng | Trạng thái / quy tắc |
|---|---|---|---|
| F-OPS-1 | Probe CPU gọi `nvidia-smi` làm mọi probe CPU báo ERROR | `kinh_nghiem/experience_faults/experiences_kaggle_platform.md` NEW-20261211-Q1 | Probe in marker trước và bắt mọi exception |
| F-OPS-2 | Kernel asset PUBLIC bị chặn (phát tán trọng số) | NEW-20261211-Q2 | Asset luôn PRIVATE cho từng tài khoản; tự động đẩy |
| F-OPS-3 | Đã accept luật mà push RTX vẫn báo "must accept rules" (k10) | NEW-20261211-Q4 | Tự tắt RTX cho tài khoản đó, thử lại khi khởi động |
| F-OPS-4 | Orchestrator chạy như tác vụ nền của agent bị giết sau 30 phút | NEW-20261211-Q5 | `setsid nohup`, kèm watcher riêng |
| F-OPS-5 | **Orchestrator EXIT vì attention và nằm im ~8 h 13 phút** (17:52:48Z → 02:06:13Z), trong khi 4 job đã xong từ ~17:46–18:16Z | `ops/state/events_anon.log`; `results_superseded/*/meta.json` utc | Đã sửa trong commit `663c5cf`: không bao giờ thoát khi còn job live hoặc việc dispatch được (`ops/qtri.py` dòng 838–845) |
| F-OPS-6 | Watcher khớp chính dòng lệnh của nó (`pgrep -f`) | Lỗi cùng loại đã ghi: HMMREF-R17, VQ-4 trong `kinh_nghiem/experience_faults/experiences_threads.md` | Sửa: chờ theo PID **[coordinator, chưa có file mô tả sự cố mới]** |
| F-OPS-7 | Rò rỉ ẩn danh trong `jobs_anon` (key của dict chưa được ẩn danh; state chứa chủ dự án) | commit `b79393e` "anonymize dict keys…"; `663c5cf` "drop owner from anon state"; `ops/qtri.py` dòng 184 | Đã sửa |
| F-OPS-8 | **Hành vi hàng đợi RTX**: tài khoản dùng nhiều bị xếp hàng 50–60+ phút, tài khoản "tươi" chạy ngay | Ví dụ: E05-v1 xếp 51 phút (07:20Z); akv-k02 lần 3 đẩy 9 lần từ 03:52Z, chạy ngay (0 phút) trên k09 lúc 09:56Z; e05v2-ld10 chạy ngay trên k11 (10:01Z); R02_Q đẩy 10 lần vẫn xếp hàng | Chính sách **SPREAD** (commit `7f707d6`, `ops/qtri.py` dòng 444–450): ít miss nhất → ít GPU job live nhất → ít lần đẩy trong 12 h nhất. Queue-timeout RTX 35 → **60 phút** theo lệnh chủ dự án (commit `68d0e64`, dòng 34). Huỷ rồi đẩy lại thì **mất vị trí hàng đợi** **[coordinator]**: khớp quan sát, mỗi lần đẩy lại lại chờ từ đầu. 5 miss trên một tài khoản ⇒ MOVE-ACC (06:29Z) |
| F-OPS-9 | **`gates.py` có tác dụng phụ ghi file**: chạy để đánh giá lại sẽ ghi đè `tracks/<t>/state/evidence/<NODE>.json` (và có thể cả `selections.json`). E05 v1 FAIL sẽ bị thay bằng BLOCKED hoặc kết quả v2; E02/E03_Q gen-v1 FAIL đã bị thay (chỉ còn trong git `3fee691`) | Phát hiện khi viết tài liệu này; đã khôi phục bằng `git checkout` | Quy tắc mới: đánh giá lại phải dùng `QTRI_TRACK_ROOT` trỏ tới bản sao state; trước khi gate một phiên bản mới, lưu bản evidence cũ thành `<NODE>_v<k>.json` |
| F-OPS-10 | **Race selection/cfg** trong `cycle()` (F-REQ-1, §3.6) | `ops/qtri.py`, `jobs.py`, `meta.json` của R03_O | **Đã sửa 10:40Z** (bước 2b, `ops/qtri.py` dòng ~685, commit `d23fdfb`); R03_O chạy lại RTN. Chưa có unit test riêng |
| F-OPS-11 | `est_h` đặt quá cao so với thời gian chạy thực (3–16 phút mỗi shard), nên thời gian thực tế bị chi phối bởi **hàng đợi**, không phải compute | `*/out/meta.json` `wall_s`; `ops/releases/*/code/jobs.py` | Thay `est_h` bằng số đo |
| F-OPS-12 | NO_GPU hai lần trên k02 ⇒ TIER-COOL 2 h | events 17:24:17Z | Quy tắc QL-A51 đã cài |
| F-OPS-13 | "Maximum batch CPU session count of 5" khi đẩy asset hàng loạt; API 429 | events 17:44–17:51Z, 10:15–10:18Z | Không tính là lỗi job; tạm dừng 90 s |

**Ghi chú tài khoản** (chỉ dùng alias):
- k01 và k02 bị chủ dự án **cho nghỉ** (không nhận job mới, `ops/start_qtri.sh` `QTRI_RETIRE="k01 k02"`).
- k01 nhiều lần báo "accounts without username (token invalid?)" (events 02:16Z–09:00Z).
- k11 ban đầu chỉ có T4 (`QTRI_T4_ONLY`), sau đó chủ dự án xác nhận dùng được RTX (commit `1625f92`; START `rtx=13 t4=0` lúc 09:54Z).
- Hiện có 13 tài khoản, 13 dùng được RTX.

### 5.3 Quy tắc vận hành rút ra (bổ sung)

1. Không thoát orchestrator khi còn job live. Attention chỉ ghi ra `attention.json`.
2. Rải job GPU sang tài khoản ít dùng. Đẩy lại chỉ khi chắc chắn job đang QUEUED. Timeout 60 phút.
3. Gate phải chạy **sau** khi plan được dựng lại; mọi cfg phụ thuộc selection phải đọc selection tại thời điểm push.
4. Đánh giá lại gate bằng bản sao state. Lưu trữ evidence cũ trước khi gate một phiên bản mới.
5. Kiểm parity của codec bit thấp bằng đầu vào giống nhau từng bit (bài học K02).
6. Screen teacher trên fit/dev trước khi tốn GPU cho node hiện tượng (bài học E03 gen-v1: dấu hiệu đã có ở E02 smoke, eligibility .18).
7. Không dùng `sleep` tiền cảnh. Watcher chờ theo PID.

### 5.4 Bổ sung kiểm toán vận hành

**Phát hiện/quy tắc còn thiếu trong bảng §5.2:**

| ID | Phát hiện | Bằng chứng | Trạng thái / quy tắc |
|---|---|---|---|
| F-OPS-14 | Lặp lại QL-A60: dùng `sleep 100; tail` tiền cảnh trong turn để chờ orchestrator; Kaggle CLI ~4–6 s/lệnh (13 lần `config view` ≈ 1 phút) dễ bị tưởng là treo | `kinh_nghiem/experience_faults/experiences_kaggle_platform.md` NEW-20261211-Q3 | Chờ bằng `run_in_background` + vòng `until` hoặc Monitor; không bao giờ `sleep` tiền cảnh (§5.3 mục 7) |
| F-OPS-15 | Sau queue-timeout, đẩy lại lên tài khoản có **ít miss nhất cho job đó**; 5 miss trên một tài khoản ⇒ MOVE-ACC | commit `b360811`; events MOVE-ACC 06:29Z (3 shard E05-v1) | Đã cài; sau đó được thay thế/bổ sung bởi SPREAD (`7f707d6`) |
| F-OPS-16 | Orchestrator thoát vì attention **3 lần** ngày 11/12 (17:02:28Z, 17:04:10Z, 17:52:48Z) với các attention `nocode-*` (node READY nhưng `jobs.py` chưa có shard) và `nogpu-k02`; các attention này **vẫn nằm trong `/tmp/qtri_work/attention.json`** (ghi 10:49Z) dù đã lỗi thời | `ops/state/events_anon.log`; commit `68cb536`, `475c5fb`, `cc20f52` ("state before attention exit") | Đã sửa hành vi thoát (F-OPS-5). Nên xoá attention cũ để tránh che attention mới |
| F-OPS-17 | **Lúc kiểm toán 11:22Z không có tiến trình orchestrator** (`ps aux` không thấy `qtri`/python); `state.json` ghi lần cuối 10:49Z; 10 job đang QUEUED trên Kaggle | quan sát trực tiếp; `/tmp/qtri_work/state.json` | **Cần khởi động lại ngay** (`setsid nohup ops/start_qtri.sh`, kèm watcher theo PID). Nguyên nhân chưa rõ **[chưa xác minh]** |
| F-OPS-18 | Bản ghi job đẩy lại giữ trường cũ của lần chạy trước (ví dụ `req-r03-o-s17`: `kaggle_state: COMPLETE`, `started_at`/`finished_at` của lần GPTQ, `tries: 2`) | `/tmp/qtri_work/state.json` | Rủi ro đọc nhầm trạng thái khi poll — **chưa kiểm** xem code poll có bỏ qua các trường này không |

**Dòng thời gian (UTC, từ `ops/state/events_anon.log` và `git log --oneline`):**

| Thời điểm | Sự kiện |
|---|---|
| 12-11 16:58–16:59Z | Bootstrap commit `e967350`; START lần đầu (13 tài khoản, rtx=12; NEW-20261211-Q4 ghi k10 gặp "must accept rules" lúc 16:58Z — tài khoản nào bị tắt RTX ở lần START này **chưa xác minh**); từ 17:03Z `rtx=12 t4=1` (k11 T4-only) |
| 17:02–17:07Z | REVIEW K08, R03N, CN → PASS (sơ bộ); 2 lần EXIT vì attention; commit `a9f2772` (17:07Z) |
| 17:20–17:28Z | GATE K01 PASS, E01 PASS (CPU cục bộ) |
| 17:22–17:24Z | K02 lần 1 trên k02 hai lần NO_GPU ⇒ TIER-COOL k02 2 h; chuyển k06 |
| 17:44Z | GATE E02 (gen v1) PASS |
| 17:52Z | R01 xong (CPU); đẩy E03_Q gen-v1 (3 shard); **EXIT vì attention ⇒ im lặng ~8 h 13 phút** |
| 12-12 02:06Z | START lại; thu 4 job đã xong từ tối trước; 02:07 GATE E03_Q gen-v1 FAIL, K02 lần 1 FAIL, R01 PASS |
| 02:16–02:38Z | REVIEW K02 → PENDING (fp32); REVIEW E02/E03_Q → PENDING (generator v2, PREREG v1.2); commit `663c5cf` (không thoát khi còn job live, cho nghỉ k01/k02, bỏ owner khỏi state ẩn danh) |
| 02:41:54Z | GATE R02_O PASS (chọn rtn); **02:42:27Z đẩy R03_O với cfg cũ (gptq) — race F-REQ-1** |
| 02:48Z | GATE K02 lần 2 (fp32 one-pass) FAIL |
| 02:59Z | GATE E02 (gen v2) PASS; 03:13:48Z GATE R03_O FAIL (GPTQ); 03:25Z GATE E03_Q (gen v2) PASS |
| 03:52Z | REVIEW K02 → PENDING (`simc`); REVIEW R03_O → FAIL "no bug" + chủ dự án duyệt họ Q; đẩy K02 lần 3 và R02_Q (QTRI_FORCE); commit `0c7c4f2` |
| 04:02–06:29Z | Chuỗi QUEUE-TIMEOUT (~35 phút) cho E05-v1, K02, R02_Q; 04:07Z commit `b79393e` (ẩn danh key dict); 06:07Z commit `b360811` (re-push lên tài khoản ít miss nhất); 06:29Z MOVE-ACC 3 shard E05-v1 sau 5 miss |
| 06:55Z | Queue-timeout RTX 35 → 60 phút (commit `68d0e64`, lệnh chủ dự án; START 06:55:20Z); các timeout sau đó cách ~60 phút (07:54Z, 08:54Z, 09:54Z) |
| 07:20–07:30Z | E05-v1 chạy (xếp 51 phút) ⇒ 07:30:22Z GATE E05 FAIL |
| 09:00:39Z | REVIEW E05 → PENDING (pivot v1.3 được duyệt); release CDQ `e6ef03166ed0` (commit `819bde8`, 09:03Z); đẩy 4 shard E05-v2 |
| 09:54Z | k11 dùng được RTX (commit `1625f92`; START rtx=13 t4=0) |
| 09:59–10:00Z | SPREAD-MOVE 5 job sang tài khoản ít dùng (commit `7f707d6`) |
| 10:03–10:04Z | K02 lần 3 xong trên k09 (xếp 0 phút) ⇒ GATE K02 PASS; đẩy K03_Q (3 shard) |
| 10:10:51Z | `cdq-e05v2-ld10` xong trên k11 (xếp 0 phút) |
| 10:15–10:36Z | 4 lần API 429 (tạm dừng 90 s) |
| 10:39:41Z | REVIEW R03_O → PENDING (INVALID, race đã sửa); 10:40Z đẩy lại 3 shard RTN; commit `d23fdfb` |
| 10:49Z | Lần ghi `state.json` cuối cùng; 11:22Z không có tiến trình orchestrator (F-OPS-17) |

**Thời gian xếp hàng đo được (sự kiện RUNNING, phút):** K02 lần 1: 13 (k06); E02 gen-v1: 12; R02_O: 21 (k01); K02 lần 2: 21; E02 gen-v2: 14; R03_O ×3: 15/15/16; E03_Q gen-v2 ×3: 19/20/20; E05-v1 pw: 36; E05-v1 ld01/ld03/ld1: 51 (sau 5 lần timeout + MOVE-ACC); K02 lần 3: 0 (k09, sau 9 lần đẩy); E05-v2 ld10: 0 (k11, tài khoản "tươi"). **Tổng số lần đẩy (PUSH)**: 68; QUEUE-TIMEOUT: 31; SPREAD-MOVE: 5; MOVE-ACC: 3.

**Chính sách điều phối gốc V3.1 cần nhớ** (`handoff_v3.1/PRIORITY_POLICY.md`, `ORCHESTRATION.md`; chưa nêu ở trên):
- Type 1 = 21 node lõi đợt 1 (7 mỗi track); Type 2 = 36 node đợt 1 còn lại + 91 node đợt 2. "Wave ≠ priority"; trì hoãn không phải xoá bỏ.
- Quy tắc 4: nếu pilot chính hỏng vì lý do **riêng của family** (kiến trúc/truy cập), được review một chẩn đoán family thứ hai hoặc pivot, phải tăng phiên bản chính sách và kiểm lại đồ thị. (Áp dụng cho REQ họ Q theo QTRI_FORCE.)
- Quy tắc 5: dừng sớm trên shard pilot phải dán nhãn pilot/futility, không phải PASS/FAIL chính thức; không hạ ngưỡng để kịp 7 giờ.
- Quy tắc 6 (timebox 7 h): sau lần profiling đầu phải ước lượng lại đường găng từ thời gian shard đo được, hàng đợi, debug; tại mốc 7 h phải chốt mọi kết quả, gate chưa giải và việc tiếp theo.
- ORCHESTRATION §5: lỗi hạ tầng được **thử lại một lần** với cfg giống hệt rồi đánh dấu BLOCKED; lỗi khoa học không phải lý do retry. Chia GPU công bằng (ban đầu 1/3 mỗi track). Nếu job đang xếp hàng mà phụ thuộc trở thành STALE ⇒ huỷ. Không dùng nhiều tài khoản để lách quota/điều khoản (plan CDQ §08 Cost discipline) — **lưu ý tuân thủ** đối với mô hình 13 tài khoản hiện tại: cần chủ dự án xác nhận các tài khoản là tài nguyên được cấp hợp lệ.
- Ngân sách kế hoạch toàn dự án: 69 họ thực nghiệm, 148 node, ~764–1716 GPU-h (`handoff_v3.1/README.md`); không phải số đo.

**Các commit đáng chú ý khác** (`git log --oneline`, nhánh `claude/hopeful-knuth-68qyvp`): `a9f2772` chuyển toàn bộ kinh nghiệm vận hành từ Quantization-AI (411 ID gộp từ 5 nhánh) + 4 mục lỗi mới, hỗ trợ tài khoản T4-only, release snapshot, gate review novelty; `8d59373` thêm NEW-20261211-Q5; `b79393e` ẩn danh key dict trong `jobs_anon`; `b360811` re-push sau timeout (F-OPS-15); các commit "qtri: results/state sync" là đồng bộ tự động.

---

## 6. Việc tiếp theo ưu tiên và quyết định đang chờ chủ dự án

> **⚠ Trạng thái ở mục này là của 12/12 ~10:40Z — đã bị thay thế bởi §8 (kết quả cuối đợt 1).**

### 6.1 Quyết định cần chủ dự án

| # | Quyết định | Phương án | Khuyến nghị |
|---|---|---|---|
| D1 | F-REQ-1: R03_O chạy GPTQ thay vì RTN đã khoá | (a) chạy lại R03_O với RTN (3 shard) và coi bản GPTQ là phụ; (b) addendum chấp nhận GPTQ | (a), sau khi sửa race — **ĐÃ LÀM 10:40Z** |
| D2 | Sửa race `cycle()` trước R03_Q / K05_Q / E06 | sửa ngay hoặc chấp nhận rủi ro | sửa ngay, kèm test trong `ops/test_qtri_policy.py` — **đã sửa 10:40Z; test còn thiếu** |
| D3 | Lưu trữ evidence cũ (E05 v1, E02/E03 gen-v1) thành file phiên bản | có / không | có |
| D4 | Đổi tên CDQ (trùng CDQuant) | trước khi viết bài | quyết định trước CFREEZE |
| D5 | Staging asset scale (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-30B-A3B, Mixtral) và code baseline chính thức (KIVI, KVQuant, OptR, Argus, GEMQ…) | khi một node CG/KG/RG có triển vọng | chuẩn bị song song, chi phí thấp |
| D6 | Nếu E05-v2 FAIL: xác nhận chuyển path E cho CDQ (đã đăng ký trước, chỉ cần ghi nhận) | — | theo PREREG v1.3 |
| D7 | Nếu R03_Q FAIL (và R03_O-RTN FAIL): kết thúc REQ, hay chỉ viết bài phân tích reweight/exchange | — | chỉ viết sau đánh giá novelty độc lập |

### 6.2 Hàng đợi công việc (theo thứ tự)

**Trước hết (bổ sung kiểm toán):** kiểm orchestrator còn sống và khởi động lại nếu cần (lúc 11:22Z không thấy tiến trình `qtri`; F-OPS-17).

1. CDQ: hoàn tất `cdq-e05v2-pw/ld1/ld3` → gate E05 (trước khi gate thì lưu `E05.json` v1).
2. REQ: R03_O-RTN (3 shard xếp hàng từ 10:40Z) → gate (lưu bản GPTQ của `R03_O.json` trước) ∥ R02_Q → R03_Q.
3. AKV: K03_Q (đang xếp hàng) → K04_Q → K05_Q → K06_Q.
4. Khi slot rảnh và chính sách cho phép: E03_L, E04_Q (sau E06/E07/CN), K13/K14/K15/K17 theo điều kiện, R14 (nếu R03/R04 mở).
5. Code đợt 2 còn thiếu (§0.3). Cập nhật `est_h` theo số đo.
6. Cập nhật `tracks/akv/state/RESEARCH_STATE.md` và `tracks/req/state/RESEARCH_STATE.md`. Cả hai vẫn ghi "no GPU/LLM result yet" (dòng 4 của `tracks/cdq/state/RESEARCH_STATE.md` cũng còn ghi "No LLM experiment has been run yet" dù phần dưới đã có E03_Q/E05), **đã lỗi thời** so với K02 PASS và R02_O/R03_O. Cập nhật thêm `tracks/req/state/NEXT_ACTIONS.md` (vẫn mô tả chuỗi R03_O → R04_O như chưa có FAIL).
7. Ghi các bài học vận hành ngày 2026-12-12 (F-OPS-5…13, F-REQ-1) vào `kinh_nghiem/experience_faults/` (`NEW-20261212-*`): hiện **chưa có mục nào** ngày 12/12 trong `kinh_nghiem/` (grep `NEW-20261212` = 0); mục mới nhất là NEW-20261211-Q1…Q5.
8. Viết unit test cho race gate→dispatch (giả lập: gate R02 ghi selection rồi cùng vòng dispatch R03, khẳng định cfg mang selection mới).
9. Thêm audit thủ công 100 cặp CDQ trước CFREEZE (plan §05), staging M5 Mistral-7B-Instruct-v0.3 nếu cần family holdout cho E16 (plan §08).

### 6.3 Điều kiện dừng / kill (tổng hợp)

| Track | Điều kiện | Nguồn |
|---|---|---|
| CDQ | E05-v2 FAIL ⇒ hết claim phương pháp, chuyển path E. Đối chứng bắt buộc của CN bằng phương pháp trong khoảng CI ⇒ rút claim novelty | `PREREG.md` v1.3; `CN_AUDIT.md` §5 |
| AKV | A05 không thắng separate/static-calib, hoặc A06 không giữ được với anchor nhân quả ⇒ pivot âm hoặc dừng; không cải thiện trên 2 family ⇒ dừng claim chính | `K08_AUDIT.md` §3; plan §09 |
| REQ | H1 fail trên cả hai pilot (O phải là lần chạy RTN hợp lệ; lần GPTQ đã INVALID) ⇒ loại; H2 fail sau pairwise ranking ⇒ loại family; NLL nhân quả xấu đi, cần thêm chuyên gia, tải tập trung ⇒ loại | plan §4 |

---

## 7. Chỉ mục file

**Kế hoạch gốc:**
- `handoff_v3.1/README.md`, `ORCHESTRATION.md`, `PRIORITY_POLICY.md`, `PRIORITY_ALL.csv`, `job_graph_all.csv` (148 node; 57 thuộc đợt 1), `gate_evidence_schema.json`, `scheduler_reference.py`, `priority_scheduler.py`.
- `handoff_v3.1/0{1_CDQ,2_AKV,3_REQ}/plan.md`, `job_graph.csv`, `PRIORITY_WAVE1.csv`, `PROMPT_TIEP_TUC.md`, `toy_reference.py`, `toy_results.json`.
- `handoff_v3.1/03_REQ/KE_HOACH_HAI_DOT.md`, `DOT_1_JOBS.csv`, `DOT_2_JOBS.csv`, `GATE_DOT_1_TO_DOT_2.csv`.

**State từng track:**
- `tracks/{cdq,akv,req}/state/PREREG.md`, `RESEARCH_STATE.md`, `NEXT_ACTIONS.md`.
- `tracks/req/state/selections.json`.

**Novelty:**
- `tracks/cdq/state/novelty/CN_AUDIT.md`, `tracks/akv/state/novelty/K08_AUDIT.md`, `tracks/req/state/novelty/R03N_AUDIT.md`.
- Evidence tương ứng: `state/evidence/{CN,K08,R03N}.json`.

**Evidence gate:**
- `tracks/cdq/state/evidence/{E01,E02,E03_Q,E05}.json` (E05 = v1 FAIL).
- `tracks/akv/state/evidence/{K01,K02}.json`.
- `tracks/req/state/evidence/{R01,R02_O,R03_O}.json`.

**Kết quả hiện hành:**
- `tracks/cdq/results/{cdq-e01, cdq-e02-m0, cdq-e03q-w2/w3/w4, cdq-e05-pw/ld01/ld03/ld1 (v1), cdq-e05v2-ld10}`.
- `tracks/akv/results/{akv-k01, akv-k02-m0}`.
- `tracks/req/results/{req-r01, req-r02-o}`. Lần chạy R03_O-RTN (đang xếp hàng) sẽ ghi vào `tracks/req/results/req-r03-o-s{17,29,43}`.

**Kết quả bị thay thế:**
- `tracks/cdq/results_superseded/{cdq-e02-m0, cdq-e03q-w2, -w3, -w4}-gen-v1`.
- `tracks/akv/results_superseded/akv-k02-m0-{bf16parity,fp32onepass}`.
- `tracks/req/results_superseded/req-r03-o-s{17,29,43}-gptq-race` (R03_O chạy nhầm GPTQ, INVALID; có trace npz `trace_L{0,3,6,9,12,15}_{clean,qprefix}.npz` dùng được cho chẩn đoán R14 kiểu GPTQ).

**Vận hành:**
- `ops/qtri.py`, `ops/start_qtri.sh`, `ops/test_qtri_policy.py`, `ops/assets/{specs.json,asset_kernel.py}`, `ops/releases/<t>/{RELEASE.json,code/{gates.py,jobs.py,run.py}}`.
- `ops/state/{nodes.json, events_anon.log, jobs_anon.json}`.
- Log sống, chỉ đọc: `/tmp/qtri_work/{events.log,state.json,attention.json}`.

**Kinh nghiệm:**
- `kinh_nghiem/README.md`, `kinh_nghiem/experience_faults/*.md` (NEW-20261211-Q1…Q5), `kinh_nghiem/quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`.

**Lệnh đánh giá lại gate** (KHÔNG chạy trực tiếp trên `tracks/<t>`, vì sẽ ghi đè evidence, xem F-OPS-9):

```bash
cp -r tracks/<t>/state /tmp/x/<t>/state; ln -s $PWD/tracks/<t>/results /tmp/x/<t>/results
QTRI_TRACK_ROOT=/tmp/x/<t> python3 ops/releases/<t>/code/gates.py <NODE> tracks/<t>/results
```

---
## Cập nhật 2026-12-12T10:40Z (điều phối viên)
- **Lỗi race đã sửa** trong `ops/qtri.py` `cycle()`: sau khi một gate ghi `selections.json`, cấu hình job của track đó được dựng lại trước bước dispatch (bước 2b). Đã đối chiếu mọi kernel đã đẩy với `jobs.py` hiện tại: chỉ `req-r03-o-s{17,29,43}` bị sai (`quant: gptq` thay vì `rtn` đã khóa ở R02_O); AKV K03_Q và CDQ E05/E05-v2 khớp.
- **R03_O (gptq) bị đánh dấu không hợp lệ** về mặt giao thức → node về PENDING; kết quả gptq giữ ở `tracks/req/results_superseded/req-r03-o-s*-gptq-race/` làm dữ liệu chẩn đoán (exchange_frac ≈ 0.032). Ba shard đã được đẩy lại với `rtn` lúc 10:40Z (k11, k04, k05). Quyết định D1/D2 coi như đã xử lý: chạy lại R03_O đúng giao thức; R02_Q/R03_Q vẫn chạy song song như owner đã duyệt.
- Lưu ý: `gates.py` ghi đè `tracks/*/state/evidence/<NODE>.json`; bằng chứng E05-v1 FAIL còn trong git (commit 3094d07).

## 8. KẾT QUẢ CUỐI ĐỢT 1 (cập nhật 2026-12-13 ~03:20Z) — phần này THAY THẾ mọi trạng thái "đang chạy/PENDING" ở §0–§3

> Đọc phần này trước. §0–§3 ghi trạng thái tới 12/12 ~10:40Z và giữ nguyên làm lịch sử (giả thuyết, lập luận, PREREG, kết quả bị thay thế). Mọi FAIL dưới đây đều đã được track agent **audit** (không tìm thấy bug). **Không ngưỡng / PREREG nào bị đổi sau khi thấy kết quả.** Trạng thái chính thức: `ops/state/nodes.json`; bằng chứng: `tracks/*/state/evidence/<NODE>.json`.

### 8.0 Kết luận ba câu
1. **REQ — DỪNG (negative).** H1 trượt trên **cả hai** họ pilot: OLMoE 2.95% và Qwen1.5-MoE 3.29% (ngưỡng ≥ 5%). Mọi kiểm tra khác của H1 đều đạt; chỉ cỡ hiệu ứng không đủ. Báo cáo: `tracks/req/REPORT_NEGATIVE.md`.
2. **CDQ — rút claim phương pháp, chuyển path E (atlas).** E05-v2 (lần pivot duy nhất) PASS trên dev, nhưng E08 (mech holdout, 2 họ × 3 seed) FAIL: ΔDNR ≈ 0. Hiện tượng (E03) và các chẩn đoán (E04/E06/E07/E12/E14/E15) PASS và báo cáo được. Báo cáo: `tracks/cdq/REPORT_NEGATIVE.md`.
3. **AKV — dừng HẲN claim chính (plan §09: không cải thiện ở cả 2 họ).** Cơ chế bù K–V có thật và lặp lại (K03_Q/L, K04_Q/L, K17_Q), nhưng A05 trượt ở cả hai họ: *static range calibration* (chi phí runtime 0) thắng AKV 14.8% (Q) và 17.1% (L). Báo cáo: `tracks/akv/REPORT_NEGATIVE.md`.

### 8.1 Bảng trạng thái node (13/12 ~03:00Z)
| Track | PASS | FAIL | Đang chạy / sắp chạy | Ghi chú |
|---|---|---|---|---|
| CDQ | E01, E02, CN, E03_Q, E03_L, E04_Q, E04_L, E05 (v2), E06, E07, E12_Q, E12_L, E14_Q, E14_L, E15_Q, E15_L | E08_Q, E08_L, E09_Q, E09_L (mô tả) | — | CG_Q/CG_L/CG_ALL bị chặn vĩnh viễn bởi E08 |
| AKV | K01, K02, K08, K03_Q, K04_Q (rescue), K03_L, K17_Q, K04_L (13/12 03:52Z) | K05_Q, K05_L (13/12 04:32Z) | — (KG_Q/KG_L/KG_ALL không thể PASS; chỉ còn K17_L chẩn đoán) | K06_Q, K07_Q, K09R_Q, K09T_Q, KG_Q, K10, K13/14/15_Q bị chặn |
| REQ | R01, R03N, R02_O, R02_Q | R03_O (rtn, hợp lệ), R03_Q | — | Mọi node R04+ cả 2 họ, cả 2 đợt bị chặn; RG_O/RG_Q nên đóng FAIL |

Lịch sử FAIL đã bị thay thế (giữ làm bằng chứng âm): CDQ E03_Q gen-v1, E05-v1; AKV K02 run1 (bf16) và run2 (fp32 one-pass), K04_Q v1 (λ=0); REQ R03_O bản GPTQ (race, INVALID).

### 8.2 REQ — chi tiết cuối
**Câu hỏi H1:** với lượng tử W3 g128 cho expert (router, k giữ nguyên), đổi 1 expert trong pool top-(k+4) có thắng tái tối ưu trọng số trên expert gốc? Thước đo (D_weight − D_swap)/D_native ở gain gốc cố định, trạng thái ẩn prefix lượng tử hoá so với teacher prefix sạch. PASS cần ≥ 5% (TB 6 layer), CI > 0, mọi seed > 0, ≥ 4/6 layer CI > 0, solver hợp lệ.

| | OLMoE-1B-7B (E=64, k=8, RTN) | Qwen1.5-MoE-A2.7B (E=60, k=4, shared expert, GPTQ) |
|---|---|---|
| H1 gộp | **2.95%** CI [2.87, 3.04] | **3.29%** CI [2.86, 3.80] |
| theo seed 17/29/43 | 3.03 / 2.95 / 2.86 | 4.04 / 2.97 / 2.85 |
| theo layer | L0 0.1, L3 2.7, L6 5.0, L9 3.9, L12 3.3, L15 2.7 | L0 1.2, L5 6.3, L9 4.7, L14 3.8, L18 2.9, L23 0.9 |
| exchange trên prefix sạch | 0.1–0.4% | 0.6–1.5% |
| gain chỉ tái tối ưu trọng số | 5.9–47% (sạch ≈ 5%) | 5.2–15% |
| gain replay route FP | 6.8–15% | 5.5–12% |
| tỉ lệ token oracle đổi expert | 44–51% | 22–47% |
| expert teacher nằm trong pool | ≥ 99% | ≥ 99% |

- **R02_Q (PASS, adapter Qwen):** hook parity 0.0; block rel err max 4.2e-3; route agreement (trừ tie) 1.0; FP NLL 2.500; logits rel err REQ-vs-native 0.044; oracle 0.33 s/1k token; peak VRAM 78.3 GB (sát giới hạn RTX PRO 6000 96 GB — họ lớn hơn cần chia layer).
- **Audit (R03_O, R03_Q):** cfg đúng (RTN 3-bit g128 cho O = lựa chọn R02_O dev NLL 2.822 vs GPTQ 2.917; GPTQ cho Q = R02_Q), protocol khớp PREREG (qprefix; layer O [0,3,6,9,12,15], Q [0,5,9,14,18,23]; 8192 token/128 doc; pool O 12 expert/33 tập, Q 8 expert/17 tập), oracle giải lại bằng SciPy độc lập khớp ≤ 3e-6, KKT ≤ 2.4e-9, 0 vi phạm, số học gate tính tay khớp. Bản GPTQ (race) của O cho 3.2% → kết luận không phụ thuộc quantizer. Cho oracle dùng mọi tập con của pool cũng không tăng.
- **Suy luận vì sao trượt:** (1) linh hoạt thành viên expert có thật nhưng chỉ ~3%; (2) sai số trọng số áp đảo, tái tối ưu trọng số thu hồi gấp 2–15× so với đổi expert; (3) trên prefix sạch gain ≤ ~1%, chỉ lớn lên dưới *route drift* của prefix lượng tử — mà replay route FP đã thu hồi nhiều hơn ⇒ phần lớn gain là "sửa lệch route" (kiểu OPERA), không phải hình học expert mới; (4) oracle đổi expert thường xuyên nhưng mỗi lần lợi ít ⇒ các expert gần tương đương.
- **Hệ quả theo PREREG:** kill criterion đạt (H1 trượt cả 2 pilot) → REQ dừng trước R05. Không có rescue áp dụng (R18 cần R05 fail, R19 cần load fail; cấm đổi bit-width; fallback discovery-only cần H1 PASS). R12B sẵn sàng về khoa học nhưng vô nghĩa và chưa code → không chạy. Chẩn đoán tuỳ chọn chưa chạy: R04_O mô tả trên trace sẵn có (CPU ~0.2 h).
- **Phát hiện mô tả còn dùng được (không claim novelty):** phân rã chính xác có CI sai số khối lượng tử W3 trên 2 họ MoE (trọng số áp đảo; thành viên ~1% sạch, ~3% dưới prefix lượng tử); route drift lớn nhưng chi phí khối phần lớn thu hồi được bằng trọng số hoặc replay route FP (đối chứng âm cho các claim "sửa routing"); bộ công cụ đã kiểm thử: oracle simplex-QP chính xác có chứng chỉ KKT, adapter MoE, RTN/GPTQ tái hiện với packing/đếm byte chính xác, lấy mẫu Horvitz–Thompson, bootstrap theo document.
- **Chưa kiểm:** distillation (R05+), W2/W4 (bị loại từ trước). Biến thể mới cần PREREG mới + dữ liệu mới.

### 8.3 CDQ — chi tiết cuối
- **E05-v2 (dev, pivot δ² không chuẩn hoá):** pointwise DNR .392 / retention .826 / PPL 36.5; λD=1 không khả thi (DNR .495, PPL 130); λD=3 .266/.909; **λD=10 .210/.934/PPL 36.1 → chọn λD=10, PASS.** (E05-v1: pw .358, ld0.1 .503, ld0.3 .435, ld1 .377 → FAIL; lý do: mục tiêu chuẩn hoá không khớp thước đo.)
- **E06 (control, mech, Holm):** true DNR .248/ret .954 thắng shuffled .308, endpoint_only .446, diag_matched .330, random_edit 1.0 (ret .016); mọi Holm p ≈ 0 → PASS (đặc hiệu theo cặp phản thực).
- **E07 (chọn solver, dev) — PHÁT HIỆN QUAN TRỌNG:** DNR_dev: GPTQ init .902; code λ0 .376 → code λsel .210; **scale λ0 .189 → scale λsel .157**; both λ0 **.139** → both λsel .283. Solver được chọn = scale. ⇒ *Chỉ riêng việc tăng sức chứa solver (scale/both) ở λD=0 đã cho phần lớn lợi ích*; λD thêm ít và có thể hại (both). Đây là giải thích hợp lý nhất cho E08 null: so sánh công bằng "cùng solver λ0 vs λ10" loại bỏ lợi thế solver.
- **E08 (mech holdout, quyết định):** Q ΔDNR −.0026 [−.0094, +.0038], giảm tương đối 1.1% (mục tiêu ≥ 10%), seed 29 đảo (.198→.254); L ΔDNR +.0026 [−.0002, +.0055], −1.4%, seed 17 đảo (.175→.193). Retention cặp: Q +2.64 pp [+2.09, +3.23], L +0.74 pp [+0.45, +1.04] (CI > 0, nhưng mục tiêu ≥ 2 pp chỉ Q đạt). Audit: đúng split mech, cùng code_sha e6ef03166ed0 với E05-v2, cùng init codes và ngân sách (896 grad eval), bootstrap cụm theo world đúng; λD=10 chọn với code solver rồi dùng với scale solver là ĐÚNG theo PREREG ("selected solver + λD") — nhưng đây là điểm yếu thiết kế đáng ghi nhận.
- **E03_L (atlas họ Llama):** teacher dev eligibility .924, mech .840, pair-correct .956/.866; ví dụ AWQ W2 DNR .999 (retention .03), AWQ W3 DNR .568 (retention .66) — hiện tượng mất biên quyết định khi lượng tử xác nhận trên họ thứ hai.
- **E04_Q/L:** mọi tiêu chí hợp lệ (null khớp RMS, khôi phục block, null xáo cặp, n_primary, hữu hạn) PASS.
- **E12 (W2/W4, dev; Δ = CDQ − pointwise):** W2 Q ΔDNR +.282 [.247,.320], Δret −51 pp; L +.063 [.028,.099], −18 pp ⇒ **CDQ hại nặng ở W2**; W4 Q +.021 [−.003,.044], +3.5 pp; L +.010 [.0001,.021], −4.1 pp. Không setting nào đủ điều kiện release.
- **E14 (factorial, dev; Δ = arm − combined, dương = arm kém hơn combined):** Q: pointwise +.026 (combined tốt hơn), relevant_only −.015 (tốt hơn combined), nuisance_only +.312 (rất kém), anchor0/margin01 ≈ 0. **L: mọi arm tốt hơn combined** (pointwise −.028, anchor0 −.045, margin01 −.045, relevant_only −.058) ⇒ trên Llama mục tiêu CDQ đầy đủ là cấu hình tệ nhất. Gợi ý: thành phần "nuisance" gây hại; "relevant-only" là ứng viên đáng thử nếu có PREREG mới.
- **E15 (cỡ tập hiệu chỉnh, dev; Δ = CDQ − pointwise):** Q n256 +.019, n512 +.025, n1024 −.0005, **n2048 +.334 (sụp, ret −10.8 pp)**; L +.015, +.002, +.018, −.004. CDQ không thắng pointwise ở cỡ nào; Q có bất ổn ở n2048 (cần điều tra nếu tiếp tục).
- **Hệ quả theo PREREG v1.3:** pivot đã dùng; cấm đổi mục tiêu/λ/tập cạnh → claim phương pháp rút, path E (atlas). E09 chỉ là kiểm tra chi phí mô tả (PPL WikiText-2 ≤ +2%, macro acc ≤ −1 pp, worst ≤ −5 pp, byte giống hệt), không cứu được CG.
- **E09_Q (mô tả, chạy 13/12 bất chấp E08 FAIL; gate FAIL 03:31Z):** cùng byte (3.148 bit/trọng số, checkpoint 982.7 MB). WikiText-2 val PPL: GPTQ init 26.81, **pointwise (scale solver, λ0) 18.69**, finalist CDQ (λD=10) 24.12. Macro acc (ARC-E/ARC-C/HellaSwag/PIQA/WinoGrande): .564 / **.599** / .577. Finalist so với GPTQ: PPL −10.0%, macro +1.27 pp (đạt); so với pointwise: PPL **+29.1%**, macro −2.28 pp, worst task −3.0 pp (trượt). ⇒ Mục tiêu CDQ **làm giảm chất lượng chung** so với chính solver pointwise. **Phát hiện phụ đáng chú ý:** solver pointwise teacher-relative (scale) cải thiện GPTQ rất mạnh ở cùng byte (PPL 26.8 → 18.7, macro +3.5 pp; họ L: 376 → 16.1 nhưng xem cảnh báo E09_L về init GPTQ) — hướng "tinh chỉnh scale sau GPTQ theo teacher" đáng kiểm tra novelty (có thể trùng các phương pháp hậu hiệu chỉnh scale đã biết).
- **E09_L (mô tả, gate FAIL 03:49Z, Llama-3.2-3B, 3.148 bit, checkpoint 1.90 GB):** PPL GPTQ init **376.4** (!), pointwise 16.12, finalist 21.65 (+34.3% so với pointwise); macro .453 / .627 / .622 (finalist −0.5 pp so với pointwise, worst −1.0 pp). ⇒ Lặp lại E09_Q: mục tiêu CDQ làm tăng PPL ~30% so với cùng solver không có nó. **Cảnh báo:** PPL 376 của GPTQ-init W3 trên Llama-3.2-3B là bất thường (GPTQ W3 g128 thường cho PPL vài chục) — có thể là init GPTQ tái hiện yếu/lỗi ở họ L, hoặc thật sự sụp ở W3. Vì vậy phát hiện phụ "pointwise cải thiện GPTQ rất mạnh" **chưa đáng tin** cho tới khi kiểm init GPTQ với một thư viện chuẩn (ví dụ AutoGPTQ/GPTQModel) trên cùng mô hình. Không ảnh hưởng tới kết luận E08/E09 (so sánh finalist vs pointwise dùng cùng init).
- **Phát hiện phụ (không phải primary):** CDQ giữ *dấu* quyết định tốt hơn (retention CI > 0 cả 2 họ) mà không giảm *độ lớn* sai lệch vi phân.

### 8.4 AKV — chi tiết cuối
- **K03_Q (PASS):** đẳng thức phân rã sai số relerr 1.3e-8; tỉ lệ (head, doc) có cross term âm: b2 .36/.37 (dev/mech), b3 .48/.47, b4 .48/.48 ⇒ có chỗ cho bù K–V.
- **K04_Q v1 (FAIL, λ=0):** discrete coupled kém RTN −54%/−32%/−15% (m=8/16/32); ridge λ=1e-2 tốt hơn RTN +38/+43/+46%. Nguyên nhân: solver rời rạc không điều chuẩn overfit probe — m=16 lỗi probe .016→.006 nhưng lỗi V held-out ×3 (.022→.064); hàng probe erank ~3/32, cond median 576–7284; ~6.5M move/doc chấp nhận dọc hướng gần-null. Caveat: ridge tâm ở V chưa lượng tử nên một phần gain là "không lượng tử V".
- **Rescue §09 duy nhất (PREREG addendum 2026-12-12 b, `akv-v2-regsolver`):** cùng solver rời rạc + regularizer plan §02, λ ∈ {0.01, 0.1} (từ danh sách arm K05), chọn λ theo m trên nửa dev chẵn, chấm A04 trên nửa lẻ (32 doc), ngưỡng giữ nguyên; thêm arm `ridge_rtn` (tâm ở điểm lưới RTN) chỉ báo cáo.
- **K04_Q rescue (PASS):** λ* m8=0.1, m16=0.1, m32=0.01; gain chọn m32 .131 (λ.01)/.126 (λ.1); oracle gap .30/.32/.33.
- **K05_Q (FAIL, quyết định):** đối chứng mạnh nhất static_calib (nmse .0482) thắng coupled (.0553): gain −14.8% [−15.7, −14.0], p_le0 = 1.0; joint không thắng coupled; 0 probe violation.

| Arm | nmse | K err | V err | cross |
|---|---|---|---|---|
| rtn | .0632 | .0404 | .0223 | +.0005 |
| coupled (λ=.01) | .0553 | .0404 | .0311 | −.0162 |
| static_calib | .0482 | .0395 | .0123 | −.0037 |

  Coupled thắng RTN +12.4% [11.8, 13.0], separate (OptR) +9.7% [9.3, 10.2] (< ngưỡng .10 kể cả khi bỏ static_calib), shuffled placebo +8.6%, joint STE +13.5% (STE −1.3% vs RTN). Encode ~0.73 s/doc (coupled) vs 0.03 s (rtn/static).
- **Suy luận:** AKV thắng nhờ cross term âm nhưng *tăng* lỗi V; static clipping gần như *giảm một nửa* lỗi V ở cùng số byte ⇒ ở 2-bit trên codec này, *chọn lưới* quan trọng hơn *định hình mã*. Kết hợp hai cái chưa tiền đăng ký → không được claim/rescue.
- **K03_L (PASS 13/12 03:14Z, Llama-3.2-3B):** identity 2.1e-8; tỉ lệ (head, doc) cross âm b2 .38/.38, b3 .47/.47, b4 .49/.49 (dev/mech) ⇒ cấu trúc cross term **lặp lại trên họ thứ hai** (đúng dự đoán ghi trước).
- **K17_Q (PASS, chẩn đoán):** bù trừ **sống sót qua output projection / GQA**: nmse sau projection coupled .0569 vs rtn .0647 vs separate .0636; cross sau projection coupled −.0179 vs rtn +.0008; cross trong nhóm GQA −.0162; tỉ lệ cancel ≈ .94 ở mọi arm. ⇒ Cơ chế AKV không phải ảo giác của đo theo head; vấn đề duy nhất là đối chứng static_calib.
- **K04_L (PASS 03:52Z, tự động dispatch sau K03_L — xem §8.6):** cùng protocol rescue-v2 đóng băng, không rescue mới; m8 trượt, m16/m32 đạt; λ* .1/.1/.01; erank 2.1–2.9; oracle gap .27–.29; chọn m=32, λ=0.01, gain nửa eval +8.2%.
- **K05_L (FAIL 04:32Z, audit `tracks/akv/state/audit_K05_L.md`: không bug):** static_calib .0848 vs coupled .0992: −17.1% [−17.8, −16.4]; static_calib vs RTN +20.9%. Coupled vs RTN +7.4% [6.9, 7.9], vs separate +4.5% [4.2, 4.8] (< .10 kể cả bỏ static_calib), vs shuffled +4.3%, vs joint STE +11.8%.

| Arm (L, 2-bit) | nmse | K err | V err | cross |
|---|---|---|---|---|
| rtn | .1072 | .0731 | .0335 | +.0006 |
| static_calib | .0848 | .0730 | .0158 | −.0040 |
| separate | .1039 | .0731 | .0307 | +.0002 |
| origkey | .1044 | .0731 | .0312 | +.0002 |
| coupled λ=.01 | .0992 | .0731 | .0399 | −.0137 |
| coupled λ=.1 | .0994 | .0731 | .0366 | −.0103 |
| ridgepolish | .0988 | .0731 | .0410 | −.0153 |
| shuffled | .1037 | .0731 | .0352 | −.0046 |
| joint STE | .1125 | .0776 | .0460 | −.0111 |

  Cơ chế giống Q: cross âm nhưng V error tăng; calibration giảm một nửa V error, K error không đổi. Hiệu ứng trên L nhỏ hơn Q (+7.4% vs +12.4% so với RTN).
- **Hệ quả:** A05 trượt ở CẢ HAI họ sau protocol rescue duy nhất → điều kiện dừng §09 đạt → **rút claim chính AKV**. KG_Q/KG_L/KG_ALL ghi FAIL/BLOCKED bằng review (trích 2 audit), không dispatch. Còn cho phép: K17_L (chẩn đoán), báo cáo âm. (Dự đoán ghi trước ở bản trước của mục này — "K05_L có khả năng cao gặp cùng vấn đề static_calib" — đã đúng.)
- **Hệ quả cũ (họ Q):** Q main claim dừng. Plan chỉ dừng claim chính hoàn toàn khi không cải thiện ở cả 2 họ ⇒ chủ dự án duyệt chạy **K03_L** (Llama-3.2-3B, cùng candidate đóng băng, không rescue mới) và **K17_Q** (chẩn đoán). Dự đoán trước (ghi trước khi có kết quả): K03_L nhiều khả năng PASS (chỉ đo cấu trúc cross term), nhưng chuỗi K04_L→K05_L có khả năng cao gặp cùng vấn đề static_calib.

### 8.5 Hướng phát triển đề xuất (mỗi hướng cần PREREG MỚI + dữ liệu mới, không tái dùng kết quả cũ)
1. **AKV-on-calibrated-grid:** bắt đầu từ static per-(layer, head) range calibration, rồi mới áp bù K–V có điều chuẩn; đối chứng bắt buộc: static_calib đơn thuần, static_calib + OptR-separate. Câu hỏi: cross term âm còn khai thác được trên lưới đã hiệu chỉnh không?
2. **CDQ "relevant-only" + solver mạnh:** E14 cho thấy relevant_only tốt hơn combined ở cả 2 họ, nuisance gây hại; E07 cho thấy solver both/scale ở λ0 đã mạnh. Thiết kế mới: so sánh trong cùng solver (both), mục tiêu chỉ trên cạnh relevant, chọn λ với *chính solver đó* (sửa điểm yếu E05→E08), mục tiêu primary = pair-sign retention (hiện là tín hiệu dương duy nhất ổn định).
3. **CDQ atlas (path E, đang hợp lệ):** viết báo cáo hiện tượng mất biên quyết định theo quantizer/bit (E03_Q/L, E04, E12, E14, E15) — có thể công bố như benchmark/phân tích.
4. **REQ:** không tiếp tục exchange; nếu muốn, hướng "route-drift repair" đã có tiền lệ (OPERA) — chỉ dùng phân rã sai số làm đối chứng âm/benchmark.
5. **Điều tra bất ổn CDQ Q n2048 (E15)** trước mọi tiếp tục CDQ.
6. **Tinh chỉnh scale sau GPTQ theo teacher (solver pointwise của CDQ, λD=0):** E09_Q cho PPL 26.8 → 18.7 và macro +3.5 pp ở cùng byte (E09_L 376 → 16.1, nghi init GPTQ họ L yếu/lỗi — kiểm bằng thư viện GPTQ chuẩn trước). Cần novelty audit trước (gần các phương pháp hậu hiệu chỉnh scale/OmniQuant-style), rồi PREREG mới với baseline mạnh (AWQ, GPTQ+tuned scale, OmniQuant) và đánh giá test thật.

### 8.6 Vận hành — phát hiện mới 12/12 tối → 13/12 (chi tiết trong `kinh_nghiem/.../experiences_kaggle_platform.md` Q12–Q18)
- **Thời gian thực tế:** RTX toàn Kaggle nghẽn 10:10Z→12:43Z và 17:43Z→20:30Z (thứ Bảy); sau 20:30Z ~50 job chạy trong ~2 h (CDQ wave 2 chạy song song 11+ job). Wall time thực tế bị chi phối bởi hàng đợi, không phải compute (job 1–30 phút).
- **Container bị thu hồi khi không có tác vụ nền** → orchestrator chết (3 lần). Fix: watcher nền 2 h làm keep-alive + check-in ≤ 2 h.
- **Crash `KeyError: 'status'`** khi PUSHFAIL job chưa từng đẩy → entry mới mặc định `TODO` (`ops/qtri.py` push_job).
- **`QTRI_FORCE` thêm cú pháp `TR/NODE!`** = chạy mô tả bất chấp cha FAIL (dùng cho CDQ E09). Hiện `ops/start_qtri.sh` mặc định: `AKV/K03_L AKV/K17_Q CDQ/E09_Q! CDQ/E09_L!`.
- **Sử dụng tài khoản (12/12, đã báo chủ dự án):** k01, k02 không dùng cả CPU lẫn GPU (giao lại được). k03–k13 chỉ cần GPU; CPU giao lại cho chủ dự án nhưng giữ 1/5 phiên CPU trống mỗi tài khoản (để đẩy asset mô hình lớn đợt 2 lên chính tài khoản chạy GPU). Ước lượng dự phòng cho 8 h: ~6 tài khoản mới (12 GPU) — tài khoản mới/ít dùng thường được cấp máy ngay; thực tế nhận 5 (k14–k18) và chúng hấp thụ phần lớn job đợt 2. Không thêm tài khoản khi nghẽn toàn cục.
- **Lịch check-in tiết kiệm token:** 90 phút → 60 phút (khi container hay chết) → 120 phút (khi đã có watcher keep-alive 2 h) → giãn 6 h khi không còn job. Tổng tác vụ nền tối đa 2 h/lượt.
- **Asset đợt 2 chưa stage:** mô hình 7B/8B/30B/Mixtral (CDQ E10/E11, AKV K10/K11, REQ R10/R11) — không cần nữa nếu không tiếp tục claim; nếu làm atlas quy mô lớn thì stage tuần tự, tôn trọng giới hạn 5 CPU.
- **Tài khoản:** 18 alias k01–k18 (k01, k02 nghỉ hưu; k14–k18 thêm 12/12 ~16:15Z, đã có asset). Mỗi tài khoản 2 GPU + 5 CPU; giữ 1 CPU trống. Tài khoản chủ dự án dùng song song CPU → "Maximum batch CPU session count of 5" khi đẩy asset (tự thử lại).
- **Hạ token:** `ops/state/{events_anon.log, jobs_anon.json}` đặt `--skip-worktree` (chủ dự án duyệt); chỉ commit khi có gate mới. Subagent không ghi được file REPORT*.md → agent chính ghi.
- **Bảo mật:** repo remote là **public**; mọi commit đã grep tên tài khoản thật + `KGAT_`; token chỉ qua env `QTRI_ACC`. Commit cũ có tên một tài khoản trong comment `ops/start_qtri.sh` — chủ dự án quyết định KHÔNG viết lại lịch sử.

- **Bài học phương pháp (kinh_nghiem):** lỗi `experience_faults/experiences_research_method.md` NEW-20261213-R1…R5 (chọn λ với solver khác solver test; thiếu baseline rẻ mạnh; solver không điều chuẩn overfit probe hạng thấp; baseline tự cài có thể hỏng — GPTQ PPL 376; headroom có ý nghĩa nhưng dưới ngưỡng); cách làm hay `experience_good/experiences_research_method.md` NEW-20261213-G1…G3.

### 8.7 Quyết định của chủ dự án trong phiên (theo thứ tự)
REQ chạy họ Q làm phép thử H1 thứ hai; CDQ dùng 1 lần pivot (v1.3); rải job; timeout hàng đợi RTX 60 phút; k11 chuyển RTX; nghỉ hưu k01/k02; không viết lại lịch sử git; chạy tự động 8 h không hỏi (12/12 15:45Z→23:40Z) — trong khung này agent đã dùng lần rescue §09 của AKV (đúng PREREG, ghi addendum trước khi chạy); thêm k14–k18; 13/12: chạy K03_L, K17_Q, E09 (mô tả). K04_L/K05_L KHÔNG được chủ dự án duyệt tường minh — orchestrator tự dispatch sau K03_L PASS (agent đã nói nhầm với chủ dự án rằng policy giữ K04_L; xem kinh_nghiem NEW-20261213-Q19). 13/12: xoá lịch kiểm tra.

### 8.8 Việc tiếp theo
1. Mọi job đã xong (13/12 04:32Z): K03_L, K17_Q, K04_L PASS; E09_Q/L, K05_L FAIL. Orchestrator đã dừng, **lịch kiểm tra tự động đã xoá theo yêu cầu chủ dự án (13/12)**. Không còn gì đang chạy. Tuỳ chọn: K17_L (chẩn đoán AKV), R04_O (mô tả REQ).
2. Đóng RG_O/RG_Q, CG_Q/CG_L/CG_ALL, KG_Q/KG_L/KG_ALL bằng review FAIL có lý do (hiện để PENDING trong nodes.json).
3. Viết báo cáo tổng hợp cuối (3 track) từ 3 file REPORT_NEGATIVE.md + atlas CDQ.
4. Nếu muốn tiếp tục nghiên cứu: chọn 1 hướng ở §8.5, viết PREREG mới.

## 9. Runbook vận hành và chỉ thị thường trực của chủ dự án (bổ sung 2026-12-13)

### 9.1 Chỉ thị thường trực (chủ dự án)
- Mọi tài khoản dùng **RTX PRO 6000** (không chuyển T4 nếu không được hỏi; hiện không job nào `t4_ok`).
- Ưu tiên **đợt 1**; slot trống là đẩy job ngay; node đợt 1 PASS thì đẩy node đợt 2 tương ứng; chạy đủ đợt 1 cả 3 track.
- Tối thiểu hoá wall time (mỗi tài khoản 2 GPU + 5 CPU phiên đồng thời; giữ 1 CPU trống).
- **Báo ngay** sự cố môi trường/tài khoản (chưa accept rules, thiếu RTX, kẹt CPU, token lỗi).
- Không đánh thức agent quá thường xuyên; script tự đẩy job; tiết kiệm token nhưng **không giảm chất lượng/độ chính xác nghiên cứu** (không đổi ngưỡng, mọi FAIL phải audit).
- Hết hạn mức (giới hạn 5 giờ) thì tạm dừng, tự chạy tiếp sau reset (check-in định kỳ đảm nhiệm).
- Nghỉ hưu k01, k02 (`QTRI_RETIRE`). Không viết lại lịch sử git. Không công khai trọng số mô hình; asset kernel private theo tài khoản. Clean-room: các track không đọc code của nhau hay repo cũ.

### 9.2 Lệnh
- Khởi động (từ thư mục repo; token chỉ qua env, **thứ tự token = alias k01…k18**, k14–k18 nối thêm 12/12):
  `QTRI_ACC="<18 token cách nhau bởi dấu cách>" setsid nohup ./ops/start_qtri.sh > /tmp/qtri_orch.out 2>&1 < /dev/null & disown`
- Tìm PID: `pgrep -f "^python3 -u ops/qtri.py loop"` (neo `^` để không tự khớp). Keep-alive: tác vụ nền `while kill -0 <PID>; do sleep 60; done` (≤ 2 h).
- Lệnh sửa state (`review <TR> <NODE> <STATUS> <lý do>`, `requeue <jobids>`, `release <TR>`, `unattn`, `status`): **dừng loop trước** (`kill <PID>`, chờ thoát), chạy với `QTRI_ACC=x QTRI_WORK=/tmp/qtri_work python3 ops/qtri.py ...`, rồi khởi động lại. `release` chạy test của track và tạo snapshot `ops/releases/<track>/`.
- Biến môi trường (`ops/start_qtri.sh`): `QTRI_FORCE` (`TR/NODE` = bỏ priority overlay, vẫn theo DAG; `TR/NODE!` = chạy mô tả bất chấp cha FAIL), `QTRI_RETIRE`, `QTRI_QUIET` (tiền tố attention không đánh thức), `QTRI_RTX_QUEUE_TIMEOUT` (mặc định 3600 s), `QTRI_T4_ONLY`, `QTRI_WORK=/tmp/qtri_work` (state.json, events.log, attention.json, kernels/ — sống qua container restart nhưng không qua thu hồi máy).
- Gate thủ công: `QTRI_TRACK_ROOT=tracks/<t> python3 tracks/<t>/code/gates.py <NODE> <results_root>` — **ghi đè** `state/evidence/<NODE>.json` (lưu bản cũ trước).
- Test orchestrator: `python3 ops/test_qtri_policy.py` (7 test) sau mỗi sửa.

### 9.3 Quy trình
- **FAIL** → gửi track agent "AUDIT ONLY: bug đo/cấu hình/gate; KHÔNG đổi ngưỡng/PREREG" → (a) bug: sửa + release + requeue; (b) FAIL thật: ghi audit, nêu hệ quả PREREG, trả bản nháp báo cáo (subagent không ghi được REPORT*.md; agent chính ghi).
- Rescue/pivot chỉ khi plan cho phép, **ghi PREREG addendum trước khi chạy**, chọn tham số chỉ bằng dev.
- **Commit:** state tự ghi `ops/state/{events_anon.log,jobs_anon.json}` đang `--skip-worktree`; khi có gate mới: `--no-skip-worktree` → `git add` → grep rò rỉ (`KGAT_` + danh sách username thật, giữ NGOÀI repo) phải = 0 → commit/push → đặt lại `--skip-worktree`. Repo remote là public.
- Sau mỗi sửa orchestrator: đối chiếu cfg trong `/tmp/qtri_work/kernels/*/script.py` với `jobs.py` hiện tại.

## 10. V0.4 ba nhánh (CSGC / FQGQ / CCIPQ) — trạng thái 2026-12-13 ~08:20Z
- Gói: `handoff_v0.4/`. DAG được nối vào `ops/qtri.py` (`V04`, `v04_graph`). `QTRI_HOLD` giữ các node cần chủ dự án duyệt; danh sách mặc định nằm trong `ops/start_qtri.sh`. Batch-size fallback: `ops/shared/bs_fallback.py`.
- **A — CSGC-KV:**
  - A-G0 PASS. A-G1 PASS dạng NARROWED-GO, rủi ro hiển nhiên CAO; chủ dự án đã ratify. A-G2 PASS (CPU synthetic: +7.40%, LCB +6.74%).
  - A2-01 (Qwen2.5-0.5B, KV 2-bit) đã đẩy lên k04 RTX lúc 07:31Z.
  - Báo cáo: `tracks/csgc/REPORT_A0_A1.md`.
- **B — FQGQ: DỪNG ở B-G2 (FAIL, 08:26Z)**. B-G0 PASS (narrowed), B-G1 PASS, B-G2 FAIL (G2c: LCB>0 ở 0/14 ô, gain trung bình −0.72; control Kronecker kiểu YAQA mạnh nhất 13/14; bỏ độ cong lại tốt hơn 8/14). B2–B5 bị cắt, 0 GPU-h. `tracks/fqgq/REPORT_B0_B1.md`, `tracks/fqgq/state/audit_B1_01.md`.
- **C — CCIPQ: ĐÃ ĐÓNG (NO-GO, chủ dự án quyết 08:15Z).**
  - PREREG v1.1 bị bác, nên C-G1 = FAIL (v1). C-G2 = FAIL (coverage 0.13, false-safe khi dịch nguồn 0.085).
  - Chi tiết: `tracks/ccipq/REPORT_NEGATIVE.md`, `tracks/ccipq/state/audit_C1_01.md`.
- Wave-1 cũ: K17_L chạy lại trên k06 sau khi hết hạn chờ ở k03; R04_O còn 2/3 job CPU.
- **Quy tắc GPU lần 5 (chủ dự án, 13/12 ~11:50Z):**
  - Tài khoản có L4 ×4 (k14–k18) được ưu tiên dùng L4 ×4; tài khoản còn lại dùng RTX.
  - Hết hạn chờ: 20 phút với L4, 40 phút với RTX. Hết hạn thì đẩy lại trên cùng tài khoản; sau 3 lần hết hạn hoặc 3 lần đẩy lỗi thì đổi tài khoản.
  - Code CSGC A2 và AKV K17 chạy song song trên mọi GPU. Kết quả 1 worker và nhiều worker byte-identical (có test).
  - Chi tiết: `kinh_nghiem/quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` §0.0.
  - 12:03Z: đã huỷ A2-01 (k06 RTX) và K17_L (k14 RTX) để đẩy lại lên L4 ×4. Lúc 12:05Z: A2-01 → k14, K17_L → k18. k16 bị cấp nhầm T4 ×2 và guard đã chặn.
