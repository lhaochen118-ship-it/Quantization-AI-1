# Cách làm hay — Phương pháp nghiên cứu: protocol, thống kê, baseline, novelty

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 60 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (11 mục)

### CQ-6 — Chạy đối chứng cho bất thường trước khi diễn giải (GPTQ b4 tệ hơn RTN b4)
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` "Kết quả"; `handoff/HANDOFF_RESEARCH.md` §3.4 · 10/12/2026
- **Cách làm:** GPTQ b4 (26.00) tệ hơn RTN b4 (25.69) trên Qwen3-0.6B dù méo dạng từng layer thấp hơn 3.4×. Chưa diễn giải; chạy đối chứng: Llama-3.2-1B GPTQ b4/b3 và Qwen3-0.6B GPTQ b4 đo thêm PPL C4 (kiểm lệch miền C4 → WikiText hoặc lan truyền lỗi tuần tự).
- **Quy tắc:** Kết quả trái kỳ vọng được ghi là "chưa kiểm chứng" cho tới khi có đối chứng model khác và miền eval khác.
- Xem thêm: QL-C4

### HMMREF-Q1 — Không tune trên test
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 1
- **Cách làm:** Mọi siêu tham số chọn trên calibration. Thay đổi thiết kế sau khi đã nhìn test phải ghi rõ trong ISSUES/DECISIONS và áp dụng đồng loạt cho mọi ô.
- **Quy tắc:** Tách tập chọn và tập báo cáo; mọi thay đổi hậu kiểm áp dụng cho toàn bộ ô.
- Xem thêm: QL-A23

### HMMREF-Q3 — Baseline được hưởng cùng thông tin với phương pháp
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 3
- **Cách làm:** Lưới data-driven, đúng input chính thức, đúng giao thức (online với online, offline với offline).
- **Quy tắc:** Kiểm từng baseline có cùng dữ liệu, input và giao thức với phương pháp đề xuất.
- Xem thêm: HMMREF-L4

### HMMREF-Q4 — Tham số rơi vào biên lưới
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 4
- **Cách làm:** Gắn cờ, mở rộng lưới một lần, run cũ đánh dấu superseded.
- **Quy tắc:** Tự động gắn cờ biên lưới trong mọi phép chọn tham số.
- Xem thêm: HMMREF-R11

### QL-A38 — Sổ cái equal-bytes phải khớp lưu trữ thật của bộ lượng tử
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A38 · 09/12/2026 (thiết kế V13)
- **Cách làm:** Ngân sách uniform tính chỉ số hoán vị act-order (32 bit/cột) mà RTN/AWQ không lưu; đưa ngân sách đó cho biến thể RTN-tier là cho không bit. V13: AWQ-RTN và tier-RTN tính không có chỉ số (`bpw_uniform_rtn`, `exact_bpw(act_order=False)`); SliM bị tính id bit nhóm và cặp (scale, mean) 1-bit.
- **Quy tắc:** So sánh cùng số byte phải tính đúng những gì mỗi phương pháp thực sự lưu.
- Xem thêm: VQ-18

### QL-C2 — Hiệu chỉnh từ dữ liệu cần co về trung vị
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` C.2 · 07/12/2026
- **Cách làm:** Co hệ số hiệu chỉnh về trung vị (empirical Bayes); tỉ số của các đại lượng nhỏ và nhiễu thì không ổn định.
- **Quy tắc:** Không dùng tỉ số thô của đại lượng nhỏ/nhiễu làm hệ số; luôn co và kẹp.
- Xem thêm: QL-A3

### QL-C3 — Smoke chỉ để bắt lỗi, không để kết luận khoa học
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` C.3 · 07/12/2026
- **Cách làm:** Smoke với calib 4×128 token có Hessian bậc thấp nên không đại diện cho kết quả 128×2048.
- **Quy tắc:** Chỉ dùng smoke để bắt lỗi, không dùng để kết luận khoa học.

### VQ-13 — Kiểm novelty bằng full text trước khi đổ CPU
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §5 mục 1 · 10/12/2026
- **Cách làm:** Trong 1 ngày đã phát hiện ASH, LeanVec-OOD, VQ-bench, PolyQ, WaterSIC… chiếm phần ý tưởng; hướng A dừng vì mọi ý chính đã có bài 2026. Tốc độ scoop cuối 2026 rất cao.
- **Quy tắc:** Đọc full text các công trình gần nhất trước khi đầu tư tài nguyên tính toán vào một hướng.

### VQ-16 — Cổng dừng định trước
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §5 mục 2 · 10/12/2026
- **Cách làm:** Hướng C dừng giả thuyết gốc sau ~3–4 giờ Kaggle nhờ ngưỡng R_crit < 1 bit đã ghi trước.
- **Quy tắc:** Ghi trước ngưỡng dừng định lượng cho mỗi giả thuyết và tuân theo khi cổng kích hoạt.

### VQ-17 — Ghi cả kết quả âm
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §5 mục 4 · 10/12/2026
- **Cách làm:** whitening < identity, pca_qaware < rand ở 1 bit, Tiered {0,2,4,8} thua, GPTQ b4 < RTN b4 — đều được ghi lại làm dữ liệu cho bài.
- **Quy tắc:** Mọi kết quả âm được ghi vào tài liệu nghiên cứu như kết quả dương.

### VQ-18 — So bit-budget công bằng
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §5 mục 5, §2.5 · 10/12/2026
- **Cách làm:** iso_* lưu thêm 1 float32/vector (joint_qaware và pca_* thì không) — phải ghi rõ khi so bit-budget.
- **Quy tắc:** Tính mọi metadata phụ mỗi vector/hàng vào ngân sách bit khi so sánh.
- Xem thêm: QL-A38

## Kế thừa từ HMM-Develop — vận hành (3 mục)

### HMM-CORE-10 — (HMM) Protocol khoá trước khi đọc kết quả
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 10; bảng ưu tiên (2026-12-08)
- **Cách làm:** Chọn biến thể và siêu tham số trên tập khác tập báo cáo; mỗi dòng kết quả mang nhãn mức bằng chứng; biến thể post-hoc đánh dấu †; kết quả âm báo như đã chạy.
- **Quy tắc:** Khoá protocol trước khi nhìn số. qlab (README 2026-12-08): chọn trên C4, báo cáo wt2 ĐÃ SỬA (A23, Qwen3-1.7B vẫn thắng 7/7); khoá PROTOCOL + tập xác nhận chưa nhìn còn GAP.

### HMM-CORE-11 — (HMM) Thống kê cấp paper
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 11; bảng ưu tiên (2026-12-08)
- **Cách làm:** Paired bootstrap theo cụm, Holm theo họ giả thuyết, gộp DerSimonian–Laird qua model/ô; đếm thắng/hoà/thua theo CI; ≥ 3 seed calibration; baseline tune ngang phương pháp.
- **Quy tắc:** qlab (README 2026-12-08): ≥ 3 seed là GAP; Holm/DL/W-T-L/cluster bootstrap MỘT PHẦN (có paired bootstrap theo cửa sổ); baseline MỘT PHẦN (best-GPTQ có act-order/fp32/damp).

### HMM-OPS-107 — (HMM) Mỗi giả thuyết có quy tắc quyết định viết sẵn trước khi đọc pilot
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L107; PDF2 §6.8; `ke_hoach/VONG_TU_DONG_01_12.md` §4
- **Cách làm:** Quy tắc GO/NO-GO viết sẵn trước khi có số pilot.
- **Quy tắc:** qlab: GAP (quy trình); xem HMM-OPS-76.

## Kế thừa từ HMM-Develop — phương pháp (41 mục)

### HMM-M-1A-1 — Khoá giao thức bằng commit trước khi đọc bất kỳ kết quả nào (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L01
- **Cách làm:** HMM có `research/PROTOCOL.md` v1–v8, addenda A–K, mỗi bản ghi "Locked at commit ..., before any result read" (DECISIONS D15, D20). Protocol nêu primary method (1 tag, vd `tier_row_fisher_234`), primary metric (ΔNLL wt2 vs best-GPTQ cùng bpw), ô (w2/w3/w4 × g128/g64/g32), model, seed, GO/NO-GO, họ Holm. Quant: THIẾU.
- **Quy tắc:** Viết protocol, commit, ghi hash vào `state/decision_log.md` rồi mới chạy wave. Xem thêm: HMM-MGAP-3.

### HMM-M-1A-2 — Errata ghi trước khi đọc kết quả; sau khi đọc không đổi quy tắc (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L02
- **Cách làm:** Addenda HMM có mục "Errata (recorded before reading results) — no rule changed"; "a prediction miss is a finding, never a reason to change a threshold".
- **Quy tắc:** Mọi sửa protocol sau lock ghi dạng `ERRATUM-n (thời điểm, trước/sau khi đọc kết quả, quy tắc có đổi không)`. Dự đoán trượt là finding, không phải lý do đổi ngưỡng.

### HMM-M-1A-3 — Công khai các ô đã lỡ nhìn trước khi lock (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L03
- **Cách làm:** PROTOCOL HMM ghi rõ "validation cell executed before lock (code check only)"; A32 (thay đổi có tham chiếu test) được liệt kê là điểm reviewer sẽ tấn công (`handoff_v4/05_SUY_LUAN.md` §7).
- **Quy tắc:** Liệt kê ô đã nhìn trước lock; toàn bộ V10 Qwen3-1.7B/4B wt2/c4 đã nhìn → coi là ô **dev**, không phải confirmation.

### HMM-M-1A-4 — Viết sẵn dự đoán, kể cả negative control (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L04
- **Cách làm:** HMM khoá dự đoán control: "duplicate channel → |Δ|≤0.002; random channel → Δ≤+0.002"; V13 synthetic khoá dự đoán trước khi sang dữ liệu thật. Quant: MỘT PHẦN (có prediction table, KV có topk control, thiếu random/shuffled cho WQ).
- **Quy tắc:** Thêm control cho WQ: random-tier cùng byte budget (≈ uniform), shuffled Fisher (mất lợi ích), 1 tier duy nhất = GPTQ (|Δ| ≤ nhiễu, kiểm code), oracle allocation (cận trên).

### HMM-M-1A-5 — Liệt kê tiêu chí thành công trước mỗi wave (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L05 (`ke_hoach/KE_HOACH_V12.md`, handoff_v4/06 §B)
- **Cách làm:** HMM đặt trước: "không ô nào dưới ảnh đơn quá 0.005; số ô thua SeqSLAM giảm so với 18/126". Quant: MỘT PHẦN (docs/04 chỉ có Go/Adjust/Kill chung).
- **Quy tắc:** Trước wave ghi số cụ thể, vd "tier thắng best-GPTQ (CI hai phía < 0) trên ≥⌈2n/3⌉ ô; không ô nào ΔNLL > +0.005 nats; gsm8k không giảm >1 điểm".

### HMM-M-1A-6 — Mỗi module có hard stop / kill criteria bằng số (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.A L06 (`research/MASTER_PLAN.md`)
- **Cách làm:** HMM có gate G0–G6, mỗi task card có Done/Go/Kill; mechanistic predictor LODO R² ≥0.5 GO, <0.3 STOP. Quant: MỘT PHẦN (SA-01..03 chưa điền kill).
- **Quy tắc:** Kill viết bằng số, vd "oracle allocation không cải thiện >0.02 nats ở W3g128 → kill tier"; "KV-SD không vượt topk control → kill".

### HMM-M-1B-3 — Tập xác nhận tuần tự, chưa từng nhìn, chọn theo quy tắc (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L09 (`research/data/G4_NEW_DATA.md`)
- **Cách làm:** HMM dùng E49, v2..v5, G1/G3/G4 "never evaluated before", chọn "every 5th unused traversal", theo dõi cạn dữ liệu ("Oxford 43/43 used"). Quant: THIẾU.
- **Quy tắc:** Dự trữ confirmation set: model chưa nhìn (Llama-3.2-1B/3B, Qwen2.5-3B, Phi), dataset chưa nhìn (PTB, LAMBADA, ARC/HellaSwag), bit/group chưa chạy (w3g256, w2.5); giữ bảng "đã dùng / còn lại"; chỉ chạy một lần sau khi khoá protocol.

### HMM-M-1B-4 — Không bỏ ô vì kết quả; liệt kê ô thiếu (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L10
- **Cách làm:** HMM: "n = cells with all folds (partial cells never scored)"; job lỗi chạy lại y hệt 1 lần, vẫn lỗi = thất bại. Quant: MỘT PHẦN (q4b có ô thiếu do T4 OOM).
- **Quy tắc:** Giữ bảng "ô dự kiến / có / thiếu + lý do"; OOM chạy lại một lần trên RTX cùng dtype, vẫn lỗi → ghi failure.

### HMM-M-1B-5 — Khai báo trước quy tắc loại trừ / collapsed regime (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L11 (`research/audit/apply_degenerate_fallback.py`)
- **Cách làm:** HMM xử lý ô bão hoà (single ≥0.95) theo quy tắc định trước, normalised gain g=Δ/(1−x) (H28). Ở Quant, ô W2 hay sụp (PPL > 1e2–1e3) khiến ΔNLL khổng lồ chi phối trung bình. Quant: THIẾU.
- **Quy tắc:** Khai báo trước: gộp bằng rank/sign hoặc log-PPL tương đối; ô có baseline PPL > X tách sang bảng "collapsed regime". Xem thêm: HMM-MGAP-10.

### HMM-M-1B-6 — Kiểm rò rỉ calib/test; tách in-domain và out-of-domain (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L12
- **Cách làm:** HMM chạy sanity F23 (random descriptor → chance, shuffled frames → mất lợi ích, reversed map). Ở Quant, ΔNLL c4 là in-domain với calib C4, wt2 là out-of-domain. Quant: MỘT PHẦN (chưa có test tự động).
- **Quy tắc:** Kiểm overlap calib C4-train với C4-val và wikitext2 train/test; báo c4 và wt2 riêng, không gộp như hai bằng chứng độc lập; xác nhận Fisher tính trên calib, không trên eval.

### HMM-M-1C-1 — Quy tắc GO chung theo đếm ô (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L13
- **Cách làm:** PROTOCOL HMM: GO iff Δ>0 trên ≥⌈2n/3⌉ ô VÀ không ô nào Δ<−0.005; STOP iff mean≤0 và <n/3 ô dương; còn lại NO-GO. Quant: THIẾU (docs/04 dùng "≥2× seed std trên ≥2 họ").
- **Quy tắc:** Với ΔNLL (âm = tốt): GO iff ΔNLL<0 trên ≥⌈2n/3⌉ ô và không ô nào ΔNLL>+δ, δ=0.005 nats (≈0.5% PPL); n = 9 ô × số model.

### HMM-M-1C-2 — Non-inferiority một phía (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L14
- **Cách làm:** HMM: cận dưới một phía 95% ΔR@1 > −δ (δ=0.005) trên mọi ô ≥10 đơn vị + điểm ước lượng ≥ −0.005. Quant: THIẾU.
- **Quy tắc:** Claim "tier không tệ hơn GPTQ ở W4" / "KV-quant không hỏng gsm8k" phải có cận trên một phía 95% của ΔNLL < +δ.

### HMM-M-1C-3 — Một primary contrast + họ Holm; post-hoc đánh † (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L15 (`research/stats_holm.py`, `research/reports/HOLM.md`)
- **Cách làm:** HMM báo theo họ: fixed_vs_single 36/40, devsel_vs_fixed 10/29, LVME_vs_fixed 9 up/5 down; S3u post-hoc † chỉ chẩn đoán. Quant: THIẾU.
- **Quy tắc:** Họ 1 = tier_primary vs best-GPTQ trên {ô × model × dataset}; họ 2 = KV methods vs KIVI-like; báo số ô cải thiện/giảm sau Holm; biến thể thêm sau (kcal, sdc, gptqnoact, -rtx) đánh †. Xem thêm: HMM-MGAP-9.

### HMM-M-1C-5 — Báo kết quả âm "như đã chạy" (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L17 (`research/handoff_v4/03_KET_QUA_TIEU_CUC.md`)
- **Cách làm:** HMM ghi D20, F80 TRACE NO-GO, V13 NO-GO, danh sách "Không làm nữa". Quant: THIẾU (`state/negative_results.md` chưa có; nội dung có ở LESSONS C4).
- **Quy tắc:** Tạo `state/negative_results.md`; vd ghi C4: lợi thế tier W3g128 −0.67 → −0.040 sau khi chữa GPTQ act_order = "phần lớn lợi ích ban đầu do baseline yếu".

### HMM-M-1C-7 — Ba vòng không kết luận ⇒ đổi chẩn đoán, không đổi ngưỡng (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L19
- **Cách làm:** Self-trigger HMM "3 inconclusive rounds ⇒ change diagnosis"; CCBF handoff §5 "make-or-break experiment". Quant: THIẾU.
- **Quy tắc:** Nếu tier vs GPTQ vẫn hoà sau 3 cải tiến biến thể → dừng tinh chỉnh, chạy oracle headroom (HMM-M-1D-3).

### HMM-M-1D-1 — Paired cluster bootstrap với đơn vị độc lập đúng (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L20
- **Cách làm:** HMM: đơn vị = sequence nếu ≥10, không thì khối 50 frame; B=2000, seed 0; tỉ số sum/sum; resample đồng thời các descriptor cùng dataset. Quant boot theo cửa sổ 2048 token (B=10000) nhưng cửa sổ wt2 cắt từ văn bản liên tục → tương quan. Quant: MỘT PHẦN.
- **Quy tắc:** Bootstrap theo khối cửa sổ (vd 4 cửa sổ liền) hoặc theo bài wt2 (heading "= ... ="), C4 theo tài liệu; gộp wt2+c4 thì resample đồng thời; cờ few-cluster khi <10 đơn vị.

### HMM-M-1D-2 — Gộp đa ô bằng DerSimonian–Laird + PI + I² (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L21 (`research/audit/stats_w1.py` `dl_meta`)
- **Cách làm:** HMM gộp bằng DL trong PHASE_A_STATISTICAL_AUDIT. Quant: THIẾU.
- **Quy tắc:** Gộp ΔNLL qua ô bit×group và qua model, báo μ, CI, τ², I², PI; I² cao → trình bày theo regime map.

### HMM-M-1D-3 — Đo headroom bằng oracle và kiểm tiền đề trước khi tối ưu (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L22 (`research/reports/R3_SYNTH.md`)
- **Cách làm:** HMM dùng 2×2 oracle swap emission/transition, R3 synthetic exact oracle. Quant: MỘT PHẦN (proxy-validity C1 có, oracle allocation chưa).
- **Quy tắc:** (a) premise check: đo phân tán độ nhạy theo hàng (Fisher/ΔNLL per row), gần đồng đều thì phân bổ không đều không thể thắng; (b) oracle allocation trên calib = cận trên; (c) proxy-validity dự đoán vs đo. Xem thêm: HMM-M-1I-6.

### HMM-M-1D-4 — Synthetic exact-oracle benchmark trước dữ liệu thật (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L23
- **Cách làm:** HMM R3_SYNTH với dự đoán khoá; V13 NO-GO khi chuyển sang thật. Quant: THIẾU.
- **Quy tắc:** Tạo ma trận trọng số tổng hợp có độ nhạy hàng biết trước (Hessian chéo giả lập), kiểm `tier_row_fisher` phục hồi phân bổ waterfilling tối ưu so với lời giải giải tích — rẻ (CPU), chặn bug.

### HMM-M-1D-5 — Kiểm dose-response (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L24
- **Cách làm:** HMM: F13 (β* theo ρ), sweep nhiễu σ, E57 (lượng dữ liệu calibration). Quant: MỘT PHẦN (có "phase-transition view" theo bpw).
- **Quy tắc:** Đo lợi ích tier theo bpw, theo số mẫu calib (32→1024) và theo mức không đồng nhất Fisher; dùng Spearman.

### HMM-M-1D-6 — Seed đúng nghĩa và ghép cặp (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L25
- **Cách làm:** HMM liệt kê seed trong PROTOCOL, đo phương sai seed bằng ICC/ANOVA một chiều. Quant chỉ 1 seed (`experiments/qlab/jobs.py` dòng 70–76: `set_seed(0)`, `calib_c4(..., seed=0)`), docs/04 yêu cầu ≥3 (≥5 main).
- **Quy tắc:** Seed = seed chọn mẫu calib; mọi method dùng cùng seed (ghép cặp); báo Δ trung bình qua seed với CI bootstrap lồng seed × khối. Xem thêm: HMM-MGAP-2.

### HMM-M-1D-8 — Báo thay đổi tương đối (normalised gain) khi lợi ích tuyệt đối nhỏ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L27
- **Cách làm:** HMM H28 dùng g=Δ/(1−x), "relative error reduction". Quant: THIẾU.
- **Quy tắc:** Báo (NLL_gptq − NLL_tier)/(NLL_gptq − NLL_bf16) — tỉ lệ khoảng cách đến bf16 được thu hẹp, ổn định qua bit hơn ΔNLL thô.

### HMM-M-1D-9 — Thống kê theo dataset/họ, không đếm ô như độc lập (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L28
- **Cách làm:** HMM handoff_v4/06 O10; `stats_e54` dùng SE bảo thủ khi ô chung đơn vị. Ở Quant, 9 ô bit×group của một model dùng chung cửa sổ eval → không độc lập. Quant: THIẾU.
- **Quy tắc:** Đặt claim cấp paper ở mức model×dataset; phân tích theo ô chỉ là phụ.

### HMM-M-1D-10 — Mô hình dự báo chế độ có kiểm chéo LODO (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L29
- **Cách làm:** HMM H27 (cây depth-2 LODO vs majority), H2 hồi quy bậc hai + cluster bootstrap theo dataset. Quant: THIẾU (tuỳ chọn).
- **Quy tắc:** Dự báo "khi nào tier thắng" từ bpw, group, độ lệch Fisher, kích thước model với leave-one-model-out; chỉ làm khi có ≥4 model.

### HMM-M-1E-4 — Cùng ngân sách byte/bpw/compute cho các nhánh (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L33
- **Cách làm:** HMM A43 fair-candidate equal-budget arms; learned vs structure equal-data. Quant: MỘT PHẦN (byte ledger có trong `RUN_PLAN_V10`).
- **Quy tắc:** Kiểm bpw thực gồm scale/zero/metadata tier; GPTQ và tier cùng số mẫu calib và seqlen; kcal chỉ so với GPTQ cùng kcal.

### HMM-M-1E-5 — Báo cả baseline mặc định và baseline đã hiệu chỉnh (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L34
- **Cách làm:** HMM A44, casevpr vs casevpr_cal. Quant: MỘT PHẦN.
- **Quy tắc:** Bảng luôn có "GPTQ mặc định" và "GPTQ tốt nhất (calib-selected)", gắn cờ rõ.

### HMM-M-1E-6 — Khảo sát baseline có phán quyết khả thi/giấy phép (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L35 (`research/reports/W8_BASELINES_SURVEY.md`, verdict A–D)
- **Cách làm:** HMM chấm verdict A–D cho từng baseline. Quant: THIẾU (docs/01_survey chỉ là khảo sát tài liệu).
- **Quy tắc:** Lập bảng QuIP#, AQLM, SqueezeLLM, OWQ, SpQR, SliM-LLM, HAWQ-like, KIVI/KVQuant: có code?, chạy được trên T4/RTX?, cùng bpw?, verdict.

### HMM-M-1F-1 — Ablation ladder từ kết quả đã lưu, không chọn mới (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.F L36 (`research/reports/W9_ABLATION.md` V0→V7)
- **Cách làm:** HMM dựng ladder V0→V7 trên config đã khoá. Quant: THIẾU (có biến thể, chưa thành ladder).
- **Quy tắc:** GPTQ → +row Fisher score → +tier waterfilling → +hai tầng (234) → +kcal; mỗi bậc một dòng ΔNLL, đúng config đã khoá.

### HMM-M-1F-2 — Kiểm cơ chế: dự đoán đo được trước, so với thực (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.F L37
- **Cách làm:** HMM THEORY T1 + dose-response F13; mechanistic predictor LODO R². Quant: CÓ một phần (C1).
- **Quy tắc:** Tính R² giữa ΔNLL dự báo bởi lý thuyết waterfilling và đo qua ô; đặt ngưỡng GO cho claim "proxy hợp lệ" (≥0.5 GO, <0.3 STOP).

### HMM-M-1F-3 — Failure analysis có cấu trúc (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.F L38 (`research/final/07_FAILURE_ANALYSIS.md`)
- **Cách làm:** HMM T4.1 phân loại lỗi định lượng (lock-in 401, outage 1104, near-miss 910), gồm cả lỗi quy trình. Quant: THIẾU.
- **Quy tắc:** Khi tier thua, phân loại theo layer (attn vs mlp), hàng outlier, gsm8k token-level (lỗi số học vs format).

### HMM-M-1F-4 — Bản đồ chế độ thay vì một con số trung bình (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.F L39 (handoff_v4/05 §2)
- **Cách làm:** HMM chia lợi lớn/nhỏ/0 theo regime, đặt claim chính ở regime phù hợp, regime khác là giới hạn trung thực. Quant: MỘT PHẦN (phase-transition view).
- **Quy tắc:** Regime map (W2 sụp, W3 vùng chuyển, W4 bão hoà) × (model nhỏ/lớn) × (g128/g32); claim chính ở vùng W3.

### HMM-M-1G-6 — Tái lập bit-identical / dung sai ghi rõ (R0) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L45
- **Cách làm:** HMM R0: R@1 giống hệt, NLL rel ≤1e-5; cross-platform 1e-6 (A48). Quant: THIẾU.
- **Quy tắc:** Chạy lại 1 ô (Qwen3-1.7B W3g128 GPTQ) trên phiên mới → PPL khớp ≤1e-4 rel cùng GPU; ghi dung sai giữa T4 và RTX.

### HMM-M-1I-1 — Claim–evidence matrix có cột "được phép viết?" (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L63 (`research/final/09_CLAIM_EVIDENCE_MATRIX.md`)
- **Cách làm:** HMM ghi câu hỏi, run_id, mức [S]/[V], ghi chú được phép viết. Quant: THIẾU (`state/claim_sheet.md` docs/05 nhắc nhưng chưa có).
- **Quy tắc:** Tạo `state/claim_sheet.md` theo template §2.5 (xem HMM-M-TPL) trước khi viết paper.

### HMM-M-1I-2 — Novelty matrix có mức xác minh tài liệu; "vắng bằng chứng ≠ mới" (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L64 (`research/NOVELTY.md`)
- **Cách làm:** HMM: closest prior art/giống/mới/verdict; mức [F] full text, [A] abstract, [L] listing; ✓/○/⚠ (⚠ không làm bằng chứng); ~25 truy vấn; kiểm forward-citation trước nộp; danh sách "claims cần tránh". Quant: MỘT PHẦN.
- **Quy tắc:** Lập bảng novelty cho tier_row_fisher vs SliM-LLM, OWQ, SqueezeLLM, HAWQ-V2/V3, BitStack, mixed-precision GPTQ, có mức xác minh và verdict.

### HMM-M-1I-3 — Tự đánh giá venue + bảng câu hỏi reviewer có mức độ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L65 (`ke_hoach/KE_HOACH_V10.md` R1–R6)
- **Cách làm:** HMM chấm rủi ro reviewer theo mức Chặn/Nặng/Vừa (vd R1 prior art). Quant: MỘT PHẦN.
- **Quy tắc:** Dùng `templates/reviewer_checklist.md` sinh R1..Rn: "baseline GPTQ yếu?", "chỉ 1 seed?", "chọn biến thể trên test?", "chỉ 2 model Qwen?", "bpw thực tính metadata?".

### HMM-M-1I-4 — Viết giới hạn trước khi có kết quả (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L66
- **Cách làm:** Quant đã làm ở RUN_PLAN_V10 §6 (tương tự HMM 03 §B). Quant: CÓ.
- **Quy tắc:** Giữ mục limitations viết trước trong mọi plan wave.

### HMM-M-1I-5 — Lý thuyết có mục "phạm vi: định lý nói gì và không nói gì" (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L67 (`CCBF_methodology.md` Remarks)
- **Cách làm:** CCBF nêu non-degeneracy, homogeneous error không tăng theo T, asymptotic. Quant: kiểm lại docs/03_deep_dives.
- **Quy tắc:** Với định lý waterfilling, ghi điều kiện (độ nhạy không đồng nhất, xấp xỉ bậc hai, độc lập hàng) và khi nào suy biến về uniform (= GPTQ).

### HMM-M-1I-7 — Mỗi thành phần phải "trả tiền" (ablation logic table) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L69 (CCBF_methodology §9)
- **Cách làm:** CCBF có bảng thành phần và "bỏ đi mất gì". Quant: THIẾU.
- **Quy tắc:** Lập bảng thành phần tier (score, số tier, waterfilling, kcal), mỗi dòng có ablation đo được.

### HMM-M-1J-1 — Chặn truy cập test bằng code, không bằng lời hứa (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.J L70 (KE_HOACH_THUC_THI_v1.1_BO_SUNG §B0.3)
- **Cách làm:** HMM monkeypatch `Episode.rows("test")` để raise trong hàm chọn, có `test_no_test_access`. Quant: THIẾU.
- **Quy tắc:** Hàm chọn biến thể/baseline trong `analyze.py` chỉ nhận dict calib; unit test raise khi truy cập khoá test `wikitext2`/`c4`.

### HMM-M-1J-2 — Lưu calib matrix một lần; mọi bộ chọn là phép tính hậu kỳ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.J L71 (§B0.1 `calib_matrix.npz`, selector S1–S4)
- **Cách làm:** HMM lưu NLL theo cấu hình × sequence calib, selector tính trên ma trận, test chạy một lần cho cấu hình được chọn. Quant: THIẾU.
- **Quy tắc:** Lưu `calib_matrix` = NLL calib-holdout của mọi (tag × ô × seed); chọn variant/GPTQ config trên đó; chỉ cấu hình được chọn (và baseline) được tính trên test cho bảng chính.

### HMM-M-TPL — Template và bộ công cụ thống kê có sẵn để dùng lại (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §2, §3
- **Cách làm:** §2 có template dán trực tiếp: 2.1 Protocol/pre-registration (addendum), 2.2 Decision log entry, 2.3 Issue entry, 2.4 Hypothesis card, 2.5 Claim–evidence matrix, 2.6 Failure analysis, 2.7 Handoff doc (5 phần), 2.8 Plan wave. §3 có công thức: 3.1 paired cluster bootstrap (B=2000, seed 0, NI một phía, McNemar cho gsm8k), 3.2 DerSimonian–Laird (sàn se 1e-3 / ~1e-4 nats, τ², I², PI), 3.3 Holm từ CI, 3.4 W/T/L theo CI, 3.5 GO/NI (δ=0.005 nats; 1.0 điểm EM gsm8k), 3.6 ICC seed, normalised gain, hồi quy chế độ H2, LODO H27, Phi/Spearman, proxy validity R² (GO ≥0.5, STOP <0.3).
- **Quy tắc:** Lấy template/công thức từ §2, §3 của file nguồn thay vì viết lại; không chép vào kho kinh nghiệm.

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (2 mục)

### QL-G-V16-1 — Thiết kế giai thừa tách nguồn Fisher khỏi nguồn Hessian/E trong cùng job
- **Nguồn:** V16 (`fis_alt`, `fisher_alt.pt`, DIRECTIONS_V16 D1/D23).
- **Cách làm:** giữ Hessian + đường D-R E cố định (C4), tính nhiều bộ ước lượng Fisher trên cùng mô hình/calib → so sánh ghép cặp sạch, chi phí GPU gần như một job. Cách này khoanh được "lỗi Qwen3 = lệch ước lượng Fisher", dẫn tới seqnorm.
- **Quy tắc:** Khi một thành phần nghi lỗi, thay đúng thành phần đó trong cùng job, kèm oracle trần và đối chứng (n×4 để tách lệch/phương sai).
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-G-V16-2 — Gating wave theo kết quả wave trước
- **Nguồn:** V16 wave 2→3→4.
- **Cách làm:** wave 3 chỉ mở hướng đã có tín hiệu (agg/seqnorm, công bằng calib); wave 4 xác nhận ở ô khó (W2, W4, seed khác). Tiết kiệm quota, mỗi wave trả lời câu hỏi do wave trước sinh ra.
- **Quy tắc:** Mỗi wave ≤ ~30 job, có tiêu chí headline viết trước; chỉ nhân seed/mô hình cho biến thể đã qua tiêu chí.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### NEW-20261213-G1 — Tiền đăng ký + audit-only cho mọi FAIL → kết luận âm sạch, không p-hacking
- **Nguồn:** `HANDOFF_STATUS.md` §8 · 12–13/12/2026.
- **Cách làm:** mọi FAIL gửi track agent với phạm vi "chỉ tìm bug đo/cấu hình/gate, KHÔNG đổi ngưỡng/PREREG"; một bug thật (race GPTQ thay RTN ở R03_O) được bắt và chạy lại; các FAIL khác được xác nhận bằng giải lại độc lập (SciPy) và tính tay số học gate. Rescue/pivot duy nhất ghi addendum TRƯỚC khi chạy, chọn tham số chỉ bằng dev (AKV: λ chọn trên nửa dev chẵn, chấm trên nửa lẻ).
- **Kết quả:** 3 báo cáo âm có thể bảo vệ được (REQ, CDQ, AKV) trong ~1.5 ngày.

### NEW-20261213-G2 — Chạy họ mô hình thứ hai làm phép thử độc lập trước khi kết luận
- **Nguồn:** REQ R03_Q, AKV K03_L, CDQ E03_L/E08_L · 12–13/12/2026.
- **Cách làm:** cùng ngưỡng, cùng code, họ khác (Qwen/OLMoE; Qwen/Llama) → phân biệt "trượt do họ" và "trượt do phương pháp"; ghi dự đoán trước khi có kết quả (AKV K03_L).

### NEW-20261213-G3 — Chẩn đoán đi kèm giải thích được nguyên nhân thất bại
- **Nguồn:** CDQ E07/E14 (solver vs mục tiêu; relevant-only vs nuisance), AKV K05 phân rã nmse = K + V + cross, K17 (sau projection/GQA), REQ phân rã weight/membership/route-replay.
- **Cách làm:** mỗi claim có node phân rã thành phần (arm "cùng solver không thành phần mới", factorial, phân rã sai số) → khi trượt, biết ngay lý do và hướng tiếp theo (HANDOFF §8.5).
