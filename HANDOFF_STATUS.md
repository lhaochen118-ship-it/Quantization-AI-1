# HANDOFF_STATUS — Trạng thái nghiên cứu đầy đủ (CDQ / AKV / REQ)

- Repo: `Quantization-AI-1`, nhánh `claude/hopeful-knuth-68qyvp`. Thời điểm chốt: **2026-12-12 ~10:30 UTC**.
- Nguồn kế hoạch gốc: `handoff_v3.1/` (bản giải nén của `Quantization_Triple_Research_Handoff_V3.1_CriticalFirst.zip`).
- Quy ước: mọi con số trong tài liệu này lấy từ file được trích dẫn (đường dẫn tương đối từ gốc repo). Những gì chỉ đến từ lời coordinator (không có file) được ghi rõ **[coordinator, chưa có file]**. Tài khoản Kaggle chỉ gọi bằng alias `kNN`.
- Phân loại bằng chứng (theo `tracks/cdq/state/RESEARCH_STATE.md` dòng 3): *identity đã kiểm* / *synthetic đo được* (không phải bằng chứng LLM) / *giả thuyết chưa kiểm* / *kết quả LLM đo được* / *âm tính* / *bị chặn*.
- Số liệu gate trong tài liệu được **tính lại** bằng `gates.py` của release snapshot (`ops/releases/<t>/code/gates.py`) trên `tracks/<t>/results` hoặc `results_superseded`. Lưu ý quan trọng: `gates.py` **ghi đè** `tracks/<t>/state/evidence/<NODE>.json` khi chạy (xem §5.4, phát hiện F-OPS-9); các file evidence đã được khôi phục từ git sau khi chạy, và các lần chạy sau dùng bản sao state trong scratchpad.

---

## 0. Tóm tắt điều hành

### 0.1 Ba câu chốt

1. **CDQ** (lượng tử hoá trọng số giữ chênh lệch biên quyết định trên cặp phản thực): *hiện tượng* đã được xác nhận trên LLM (E03_Q PASS, 8 cặp quantizer tách được R_cov với CI loại 0). *Phương pháp*: E05-v1 FAIL (không có hàm mục tiêu vi phân nào khả thi). Chủ dự án duyệt **một lần pivot duy nhất** (PREREG v1.3: δ² không chuẩn hoá, λD ∈ {1,3,10}). E05-v2 đang chạy: 1/4 shard xong (λD=10), 3 shard đang xếp hàng. **E05-v2 FAIL ⇒ kết thúc claim phương pháp, chuyển path E (atlas khám phá).**
2. **AKV** (bù sai số K–V đối kháng trong KV cache): K01, K02 và K08 (novelty, sơ bộ) đều PASS. K02 phải chạy 3 lần: bf16 FAIL, fp32 one-pass FAIL, rồi `simc` PASS lúc 10:04Z. Sau đó K03_Q (3 shard) đã được đẩy và đang xếp hàng. **Chưa có bằng chứng LLM nào về cơ chế AKV.**
3. **REQ** (trao đổi route chuyên gia cho MoE lượng tử hoá): R03_O FAIL H1. Phần trao đổi gộp 3 seed = **3.20%** [CI 3.10%, 3.33%], dưới ngưỡng 5%. Chủ dự án duyệt chạy họ Q (Qwen1.5-MoE) làm phép thử H1 thứ hai với cùng ngưỡng (`QTRI_FORCE`). R02_Q đã bị đẩy lại 10 lần vì hàng đợi và vẫn đang xếp hàng. **Phát hiện mới trong lúc viết tài liệu (F-REQ-1, §3.6):** R03_O chạy bằng quantizer **GPTQ**, trong khi R02_O đã chọn và khoá **RTN**. Nguyên nhân là một race trong `ops/qtri.py`. Phát hiện này cần chủ dự án quyết định trước khi coi R03_O FAIL là phán quyết cuối.

### 0.2 Bảng trạng thái 57 node đợt 1 (theo `handoff_v3.1/job_graph_all.csv`, wave=1)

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
| K03_L … K09T_L (7 node) | 2 | PENDING | chờ K06_Q + K08 (`PRIORITY_ALL.csv`) |
| KG_L | 2 | PENDING | |
| KG_ALL | 2 | PENDING | |

**REQ (20 node)**

| Node | Loại | Thực tế | Bằng chứng / ghi chú |
|---|---|---|---|
| R01 | 1 | **PASS** | `tracks/req/state/evidence/R01.json` |
| R03N | 1 | **PASS (sơ bộ, có điều kiện)** | `tracks/req/state/novelty/R03N_AUDIT.md` |
| R02_O | 1 | **PASS** | chọn `R02_O.quant = rtn` (`tracks/req/state/selections.json`) |
| R03_O | 1 | **FAIL** (H1) | 3.20% < 5%; chạy bằng GPTQ, không phải RTN (F-REQ-1) |
| R04_O, R05_O, R06_O | 1 | **BLOCKED** (hậu duệ của FAIL) | `nodes.json` vẫn ghi PENDING |
| R07_O, R08_O, R09_O, RG_O | 2 | **BLOCKED** | như trên |
| R02_Q | 2 | **RUNNING** (xếp hàng, ép bằng `QTRI_FORCE`) | đẩy 10 lần từ 03:53Z |
| R03_Q | 2 | PENDING (ép bằng `QTRI_FORCE`) | cần `R02_Q.quant` |
| R04_Q … R09_Q, RG_Q | 2 | PENDING | chỉ chạy nếu R03_Q PASS H1 |

Tổng 57 node:
- **10 PASS**: E01, E02, CN, E03_Q, K01, K02, K08, R01, R03N, R02_O.
- **1 FAIL**: R03_O.
- **3 RUNNING**: E05, K03_Q, R02_Q.
- **7 BLOCKED**: R04_O–R09_O, RG_O.
- **36 PENDING**: CDQ 12, AKV 16, REQ 8. Không node đợt 1 nào ở trạng thái NOT CODED: mọi node thực nghiệm đợt 1 đều có shard trong `jobs.py`, còn node gate (CG/KG/RG) được tính trong `gates.py`.

### 0.3 Đợt 2 (91 node): đã code / chưa code

| Track | Đã code (có shard trong `ops/releases/<t>/code/jobs.py`) | Chưa code / bị chặn vì asset |
|---|---|---|
| CDQ | E12_Q/L, E14_Q/L, E15_Q/L | E10, E11 (thiếu Qwen2.5-7B / Llama-3.1-8B); E13B/E13 (OmniQuant, EfficientQAT, QuIP#, AQLM, QDPO, Jacobian-matching); E16 (OOD generator); E17; E18/E19 (có điều kiện); E20 (kernel); E12S_*; CFREEZE/E21–E23 (`tracks/cdq/state/RESEARCH_STATE.md` dòng 41–42) |
| AKV | K13_Q/L, K14_Q/L, K15_Q/L, K17_Q/L | K10/K11 (Qwen2.5-7B / Llama-3.1-8B), K12B (code chính thức KIVI/KVQuant/OptR/Argus), K12, K16, K20, K13S/K17S, K18/K19, KFREEZE/K21–K23 (`tracks/akv/state/RESEARCH_STATE.md` dòng 24) |
| REQ | R13_O/Q, R14_O/Q, R15_O/Q | R12B/R12 (baseline ngoài mạnh), R17 (cơ chế nhân quả), R10/R11/R11M/R11M0 (scale: Qwen3-30B-A3B, Mixtral-8x7B), R16 (OOD), R18/R19 (rescue có điều kiện), R20+, RALL/RFREEZE/R21–R23 (`tracks/req/state/NEXT_ACTIONS.md` dòng 7) |

Asset đã staging (`ops/assets/specs.json`): Qwen2.5-0.5B/1.5B (+Instruct), Llama-3.2-3B (+Instruct), OLMoE-1B-7B-0924, Qwen1.5-MoE-A2.7B (2 phần), dữ liệu C4/WikiText-2/ARC/… **Chưa có**: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-30B-A3B-Base, Mixtral-8x7B, code baseline chính thức.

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

**R03_O (3 seed 17/29/43, setting qprefix): FAIL ở H1** (gate tính lại, khớp `tracks/req/state/evidence/R03_O.json`):
- exchange_frac gộp **.0320**, CI [.0310, .0333], **< .05**.
- Mọi điều kiện khác đều đạt:
  - mỗi seed dương: .0338 [.0325, .0353], .0305 [.0282, .0334], .0317 [.0301, .0337];
  - 6/6 lớp có CI dương;
  - 0 vi phạm nesting;
  - KKT 1.5e-9.

Bảng theo lớp, trung bình 3 seed, đọc từ `req-r03-o-s*/out/r03_summary.json`:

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
- Hậu duệ R04_O–RG_O bị chặn. R14_O (chẩn đoán CPU từ trace R03) về kỹ thuật vẫn khả thi vì trace đã có, nhưng theo DAG cần R03 + R04.

### 3.6 PHÁT HIỆN MỚI F-REQ-1: R03_O chạy sai quantizer đã khoá (race trong orchestrator). CẦN QUYẾT ĐỊNH

- **Bằng chứng:**
  - `tracks/req/state/selections.json` = `{"R02_O.quant": "rtn"}`, ghi lúc gate R02_O (02:41:54Z, commit `b5753f2`).
  - `tracks/req/results/req-r03-o-s{17,29,43}/out/meta.json` có `cfg.quant = "gptq"`, và `quant.json` có `"method": "gptq"`.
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

### 3.7 Rủi ro

- H2 là gate quyết định và rủi ro cao (toy student ~0).
- GPTQ dùng Hessian từ prefix FP, không phải đầu vào đã lượng tử tuần tự (sai lệch có ghi trong `RESEARCH_STATE.md`).
- Metric chiếu/Jacobian (R04) chưa chạy.
- Rủi ro headroom ở W3 đã thành hiện thực trên họ O.
- R03N chưa đọc đầy đủ: SRA-MoE, MENDS-MoE, Route-Consistent Adaptation, 2612.12529 full text, appendix GEMQ.

### 3.8 Kế hoạch

- **Ưu tiên:**
  - quyết định F-REQ-1;
  - R02_Q → R03_Q (3 seed).
- **Nếu R03_Q PASS H1:** chuỗi Q gồm R04_Q → R05_Q (H2; R18 nếu FAIL mà vẫn có dung lượng) → R06_Q → R07_Q ∥ R09_Q → R08_Q → RG_Q.
- **Nếu R03_Q FAIL (và R03_O vẫn FAIL sau khi chạy lại với RTN):** dừng REQ theo kill criterion. Có thể viết bài phân tích (atlas reweight vs exchange) chỉ khi đánh giá novelty độc lập so với OPERA/"What to Protect" (plan §4).
- **Chưa code:** R12B/R12, R17, R10/R11, R16, R20+.
- **Chưa có asset:** Qwen3-30B-A3B, Mixtral (cần kiểm tra smoke bộ nhớ, plan §7).
- **Re-audit novelty** (R03N-v2) trước RFREEZE, có OpenReview.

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
| F-OPS-10 | **Race selection/cfg** trong `cycle()` (F-REQ-1, §3.6) | `ops/qtri.py`, `jobs.py`, `meta.json` của R03_O | **Chưa sửa**; cần làm trước R03_Q / K05_Q / E06 |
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

---

## 6. Việc tiếp theo ưu tiên và quyết định đang chờ chủ dự án

### 6.1 Quyết định cần chủ dự án

| # | Quyết định | Phương án | Khuyến nghị |
|---|---|---|---|
| D1 | F-REQ-1: R03_O chạy GPTQ thay vì RTN đã khoá | (a) chạy lại R03_O với RTN (3 shard) và coi bản GPTQ là phụ; (b) addendum chấp nhận GPTQ | (a), sau khi sửa race |
| D2 | Sửa race `cycle()` trước R03_Q / K05_Q / E06 | sửa ngay hoặc chấp nhận rủi ro | sửa ngay, kèm test trong `ops/test_qtri_policy.py` |
| D3 | Lưu trữ evidence cũ (E05 v1, E02/E03 gen-v1) thành file phiên bản | có / không | có |
| D4 | Đổi tên CDQ (trùng CDQuant) | trước khi viết bài | quyết định trước CFREEZE |
| D5 | Staging asset scale (Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Qwen3-30B-A3B, Mixtral) và code baseline chính thức (KIVI, KVQuant, OptR, Argus, GEMQ…) | khi một node CG/KG/RG có triển vọng | chuẩn bị song song, chi phí thấp |
| D6 | Nếu E05-v2 FAIL: xác nhận chuyển path E cho CDQ (đã đăng ký trước, chỉ cần ghi nhận) | — | theo PREREG v1.3 |
| D7 | Nếu R03_Q FAIL (và R03_O-RTN FAIL): kết thúc REQ, hay chỉ viết bài phân tích reweight/exchange | — | chỉ viết sau đánh giá novelty độc lập |

### 6.2 Hàng đợi công việc (theo thứ tự)

1. CDQ: hoàn tất `cdq-e05v2-pw/ld1/ld3` → gate E05 (trước khi gate thì lưu `E05.json` v1).
2. REQ: D1/D2 → R02_Q → R03_Q (± chạy lại R03_O với RTN).
3. AKV: K03_Q (đang xếp hàng) → K04_Q → K05_Q → K06_Q.
4. Khi slot rảnh và chính sách cho phép: E03_L, E04_Q (sau E06/E07/CN), K13/K14/K15/K17 theo điều kiện, R14 (nếu R03/R04 mở).
5. Code đợt 2 còn thiếu (§0.3). Cập nhật `est_h` theo số đo.
6. Cập nhật `tracks/akv/state/RESEARCH_STATE.md` và `tracks/req/state/RESEARCH_STATE.md`. Cả hai vẫn ghi "no GPU/LLM result yet", **đã lỗi thời** so với K02 PASS và R02_O/R03_O. Cập nhật thêm `tracks/req/state/NEXT_ACTIONS.md` (vẫn mô tả chuỗi R03_O → R04_O như chưa có FAIL).

### 6.3 Điều kiện dừng / kill (tổng hợp)

| Track | Điều kiện | Nguồn |
|---|---|---|
| CDQ | E05-v2 FAIL ⇒ hết claim phương pháp, chuyển path E. Đối chứng bắt buộc của CN bằng phương pháp trong khoảng CI ⇒ rút claim novelty | `PREREG.md` v1.3; `CN_AUDIT.md` §5 |
| AKV | A05 không thắng separate/static-calib, hoặc A06 không giữ được với anchor nhân quả ⇒ pivot âm hoặc dừng; không cải thiện trên 2 family ⇒ dừng claim chính | `K08_AUDIT.md` §3; plan §09 |
| REQ | H1 fail trên cả hai pilot ⇒ loại; H2 fail sau pairwise ranking ⇒ loại family; NLL nhân quả xấu đi, cần thêm chuyên gia, tải tập trung ⇒ loại | plan §4 |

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
- `tracks/req/results/{req-r01, req-r02-o, req-r03-o-s17/s29/s43}`. Trace npz theo từng lớp nằm trong R03.

**Kết quả bị thay thế:**
- `tracks/cdq/results_superseded/{cdq-e02-m0, cdq-e03q-w2, -w3, -w4}-gen-v1`.
- `tracks/akv/results_superseded/akv-k02-m0-{bf16parity,fp32onepass}`.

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
