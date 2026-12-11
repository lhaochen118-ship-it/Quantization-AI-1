# B_METHOD — Kinh nghiệm phương pháp nghiên cứu rút từ HMM-Develop, áp dụng cho Quantization-AI

- Nguồn: `/home/user/hmm-develop`, nhánh `hmm-core-localization`, commit `40911ff` (chỉ đọc, không sửa).
- Đích: `/home/user/Quantization-AI-` (W/KV quantization; Qwen3-1.7B/4B, SmolLM2; `tier_row_fisher*` vs best-GPTQ; ΔNLL wikitext2/c4, gsm8k; ô bit×group; seed).
- Phạm vi: **chỉ phương pháp và quy trình**, không phải khoa học HMM/VPR. Phần kỹ thuật hạ tầng (Kaggle, sched, L4x4, ENGINEERING_LESSONS) đã có trong `experiments/hmm_ref/`, không lặp lại ở đây.
- Ký hiệu đường dẫn nguồn: `H:` = `/home/user/hmm-develop/`, `Q:` = `/home/user/Quantization-AI-/`.
- Trạng thái ở cột "Quant": **CÓ** = repo Quant đã làm; **MỘT PHẦN**; **THIẾU** = gap.

---

## 0. Tóm tắt trong 12 dòng

1. HMM thành công ở mặt quy trình nhờ: giao thức **khoá bằng commit trước khi đọc kết quả**, tập xác nhận **chưa từng nhìn**, quy tắc GO/NO-GO viết sẵn, và **registry** là nguồn duy nhất cho mọi bảng.
2. Thống kê chuẩn: paired cluster bootstrap (B=2000), DerSimonian–Laird gộp theo ô/dataset, Holm theo họ giả thuyết, W/T/L theo CI (không theo ngưỡng điểm), non-inferiority một phía.
3. Mọi kết quả mang **mức bằng chứng** ([V]/[S]/[P]/[R]/[H]/[L]); biến thể post-hoc đánh dấu † và chỉ là chẩn đoán.
4. Kết quả âm được báo **như đã chạy**; run lỗi giữ lại với trạng thái `invalid`/`superseded`, không xoá.
5. Baseline được hưởng lưới tham số rộng như phương pháp (lỗi A21–A26, A33, A34 là bài học đắt nhất).
6. Trước khi tin một phương pháp: oracle headroom, negative control, sanity/leakage test, synthetic exact-oracle (R3), dose-response.
7. Quy trình phiên: STATE (3 việc tiếp theo + blocker), DECISIONS, ISSUES, FINDINGS, HYPOTHESES (tiêu chí ủng hộ/bác bỏ), handoff hợp nhất.
8. Viết paper: claim–evidence matrix có cột "được phép viết?", novelty matrix có mức xác minh tài liệu, bảng câu hỏi reviewer.
9. Gap lớn nhất của Quant: chưa có giao thức khoá; "best tier variant" chọn trên test; chỉ 1 seed calibration; chưa Holm/DL; `state/hypotheses`, `state/experiments` rỗng; STATUS/budget cũ.
10. Gap kế: chưa có registry run (code_sha, config_hash, status overlay), chưa có tập xác nhận giữ lại (model/dataset/bit chưa nhìn).
11. Không tìm thấy secret thật trong các file đề xuất copy (`KGAT_` chỉ xuất hiện trong câu cảnh báo); nhưng file handoff có tên tài khoản Kaggle cá nhân → nên lược khi copy.
12. CCBF (thử nghiệm phụ trong cùng repo) cho bài học: kiểm **tiền đề** của phương pháp (độ dị biệt mà phương pháp khai thác) trước khi chạy lớn; nếu tiền đề không có thì pivot trung thực.

---

## 1. Danh mục bài học (đầy đủ)

Mỗi mục: **Quy tắc** — **Sự cố / bằng chứng** (đường dẫn) — **Áp dụng cho Quantization-AI** (+ trạng thái Quant).

### 1.A. Pre-registration và khoá giao thức

**L01. Khoá giao thức bằng commit TRƯỚC khi đọc bất kỳ kết quả nào.**
- Bằng chứng: `H:research/PROTOCOL.md` (v1–v8, addenda A–K), mỗi bản có "Locked at commit ..., before any result read". Handoff V10 Part 1.3; DECISIONS D15, D20.
- Áp dụng: tạo `Q:docs/PROTOCOL_V11.md` (hoặc `experiments/PROTOCOL.md`) ghi: primary method (một tag cụ thể, ví dụ `tier_row_fisher_234`), primary metric (ΔNLL wt2 vs best-GPTQ cùng bpw), ô (w2/w3/w4 × g128/g64/g32), model, seeds, tiêu chí GO/NO-GO, họ Holm. Commit, ghi hash vào `state/decision_log.md`, rồi mới chạy wave tiếp. **Quant: THIẾU** (RUN_PLAN_V10 có prediction table nhưng không phải protocol khoá; nhiều biến thể thêm sau khi thấy kết quả).

**L02. Errata trước khi đọc kết quả; sau khi đọc thì không đổi quy tắc.**
- Bằng chứng: PROTOCOL addenda có mục "Errata (recorded before reading results) — no rule changed"; "a prediction miss is a finding, never a reason to change a threshold".
- Áp dụng: mọi sửa protocol sau lock ghi dạng `ERRATUM-n (thời điểm, trước/sau khi đọc kết quả, quy tắc có đổi không)`. **Quant: THIẾU.**

**L03. Công khai (disclosure) khi đã lỡ thấy dữ liệu xác nhận.**
- Bằng chứng: PROTOCOL: "validation cell executed before lock (code check only)" được ghi rõ; A32 (thay đổi có tham chiếu test) liệt kê là điểm reviewer sẽ tấn công (`handoff_v4/05_SUY_LUAN.md` §7).
- Áp dụng: liệt kê ô nào đã nhìn trước khi lock (toàn bộ V10 Qwen3-1.7B/4B wt2/c4 đã nhìn → các ô này là **dev**, không phải confirmation). **Quant: THIẾU.**

**L04. Dự đoán viết sẵn, kể cả negative control.**
- Bằng chứng: PROTOCOL addendum: "duplicate channel → |Δ|≤0.002; random channel → Δ≤+0.002"; V13 (synthetic) locked predictions trước khi chuyển sang dữ liệu thật.
- Áp dụng: thêm control: (a) **random-tier allocation** cùng byte budget (dự đoán: tệ hơn Fisher, ≈ uniform); (b) **shuffled Fisher** (hoán vị điểm Fisher giữa các hàng) → mất lợi ích; (c) **tier với 1 tier duy nhất** = GPTQ (|Δ| ≤ nhiễu, kiểm code); (d) **oracle allocation** (dùng ΔNLL thật theo hàng trên calib) = cận trên. **Quant: MỘT PHẦN** (`RUN_PLAN_V10` có bảng prediction; KV có topk control; thiếu random/shuffled control cho WQ).

**L05. Tiêu chí thành công liệt kê trước mỗi wave (B6 1–5).**
- Bằng chứng: `H:ke_hoach/KE_HOACH_V12.md`, handoff_v4/06 §B: "Tiêu chí thành công đặt trước: không ô nào dưới ảnh đơn quá 0.005; số ô thua SeqSLAM giảm so với 18/126".
- Áp dụng: trước wave ghi: "tier thắng best-GPTQ (CI hai phía < 0) trên ≥⌈2n/3⌉ ô; không ô nào ΔNLL > +0.005 nats; gsm8k không giảm >1 điểm". **Quant: MỘT PHẦN** (docs/04 có bảng Go/Adjust/Kill chung, không cụ thể theo wave).

**L06. Hard stop / kill criteria cho mỗi module.**
- Bằng chứng: `H:research/MASTER_PLAN.md` gate G0–G6, mỗi task card có Done/Go/Kill; mechanistic predictor LODO R² ≥0.5 GO, <0.3 STOP.
- Áp dụng: SA-01..03 (INTEGRATED_MASTER_PLAN) phải có kill viết số: ví dụ "nếu oracle allocation không cải thiện >0.02 nats ở W3g128 → kill tier"; "nếu KV-SD không vượt topk control → kill". **Quant: MỘT PHẦN** (Integrated plan yêu cầu nhưng chưa điền).

### 1.B. Tách dữ liệu: chọn trên calibration, test một lần, xác nhận chưa nhìn

**L07. Mọi lựa chọn (siêu tham số, biến thể, baseline config) chỉ dùng calibration.**
- Bằng chứng: OURS = chọn theo NLL calibration + fallback (`handoff_v4/05` §4); casevpr vs casevpr_cal chọn theo best CALIBRATION, hoà thì theo thứ tự lưới; A32 là sai phạm được ghi.
- Áp dụng: `Q:experiments/qlab/analyze.py` dòng 65–69 `best_gptq` chọn GPTQ tốt nhất theo **PPL wt2 test** (bảo thủ cho tier, chấp nhận được nếu ghi rõ); nhưng dòng 124–127 "best tier variant" chọn `min(ppl_wikitext2)` trên **test** → **thiên vị cho phương pháp**. Sửa: chọn biến thể tier theo NLL trên một tập **calib-holdout** (ví dụ 32 chuỗi C4 train không dùng để quantize), hoặc cố định primary variant trong protocol; bảng "best tier" đổi tên thành "oracle-over-variants (†, chẩn đoán)". **Quant: THIẾU — ưu tiên cao.**

**L08. Test đánh giá một lần cho mỗi (method, config).**
- Bằng chứng: PROTOCOL; A63 (H37 vượt ngưỡng trên 148/153 ô nhưng không qua trên đủ ô) → "không đọc kết quả từng phần".
- Áp dụng: `RESULTS_V10.md` được sinh lại trong lúc wave chạy → dễ đọc kết quả từng phần và chỉnh kế hoạch. Quy tắc: chỉ chạy `analyze.py` cho quyết định khi wave đủ ô; các lần xem giữa chừng chỉ kiểm sức khoẻ (NaN, PPL>1e3), ghi vào log. **Quant: THIẾU.**

**L09. Tập xác nhận tuần tự, chưa từng nhìn, chọn theo quy tắc.**
- Bằng chứng: E49, v2..v5, G1/G3/G4 "never evaluated before"; chọn "every 5th unused traversal", "pose-only selection R1–R5"; theo dõi cạn dữ liệu "Oxford 43/43 used" (`H:research/data/G4_NEW_DATA.md`).
- Áp dụng: dự trữ **confirmation set**: (a) model chưa nhìn (ví dụ Llama-3.2-1B/3B, Qwen2.5-3B, Phi), (b) dataset chưa nhìn (PTB, LAMBADA, ARC/HellaSwag zero-shot), (c) bit/group chưa chạy (w3g256, w2.5 mixed). Ghi bảng "đã dùng / còn lại". Chỉ chạy confirmation sau khi protocol khoá, chạy một lần. **Quant: THIẾU.**

**L10. Ô thiếu không bao giờ bị bỏ vì kết quả; liệt kê ô thiếu.**
- Bằng chứng: "n = cells with all folds (partial cells never scored)"; "không ô nào bị bỏ vì kết quả"; failed jobs chạy lại y hệt 1 lần, vẫn lỗi = tính là thất bại.
- Áp dụng: q4b (Qwen3-4B) có ô thiếu/T4 OOM → bảng "ô dự kiến / có / thiếu + lý do". OOM chạy lại một lần trên RTX cùng dtype; vẫn lỗi → ghi failure. **Quant: MỘT PHẦN.**

**L11. Quy tắc loại trừ (saturation/collapse) phải khai báo trước.**
- Bằng chứng: degenerate fallback (`H:research/audit/apply_degenerate_fallback.py`), ô bão hoà (single ≥0.95) xử lý theo quy tắc định trước; H28 normalised gain g=Δ/(1−x).
- Áp dụng: ô W2 nhiều khi sụp (PPL > 1e2–1e3) → ΔNLL khổng lồ chi phối trung bình. Khai báo trước: báo ΔNLL nhưng gộp bằng rank/sign hoặc log-PPL tương đối; ô có baseline PPL > X được tách bảng "collapsed regime". **Quant: THIẾU.**

**L12. Rò rỉ calib/test.**
- Bằng chứng: F23 sanity (random descriptor → chance, shuffled frames → mất lợi ích, reversed map); A32.
- Áp dụng: kiểm overlap calib C4-train với C4-val (khác split, OK) và wikitext2 train/test; lưu ý ΔNLL c4 là **in-domain** với calib C4 còn wt2 là out-of-domain → báo riêng, không gộp như hai bằng chứng độc lập. Kiểm Fisher tính trên calib, không trên eval. **Quant: MỘT PHẦN** (chưa có test tự động).

### 1.C. Quy tắc quyết định (GO / NO-GO / NI)

**L13. Quy tắc GO chung.**
- Bằng chứng: PROTOCOL: GO iff Δ>0 trên ≥⌈2n/3⌉ ô VÀ không ô nào Δ<−0.005; STOP iff mean≤0 và <n/3 ô dương; còn lại NO-GO.
- Áp dụng (dấu đảo vì ΔNLL âm = tốt): GO iff ΔNLL<0 trên ≥⌈2n/3⌉ ô và không ô nào ΔNLL>+δ, δ=0.005 nats (≈0.5% PPL). n = 9 ô × số model. **Quant: THIẾU** (docs/04 dùng "≥2× seed std trên ≥2 họ").

**L14. Non-inferiority một phía.**
- Bằng chứng: PROTOCOL: cận dưới một phía 95% ΔR@1 > −δ (δ=0.005) trên mọi ô ≥10 đơn vị + điểm ước lượng ≥ −0.005.
- Áp dụng: cho claim "tier không tệ hơn GPTQ ở W4" hoặc "KV-quant không làm hỏng gsm8k": cận trên một phía 95% của ΔNLL < +δ. **Quant: THIẾU.**

**L15. Primary contrast duy nhất + họ Holm; post-hoc đánh †.**
- Bằng chứng: `H:research/stats_holm.py`, `H:research/reports/HOLM.md` (fixed_vs_single 36/40, devsel_vs_fixed 10/29, LVME_vs_fixed 9 up/5 down); S3u post-hoc † chỉ chẩn đoán.
- Áp dụng: họ 1 = tier_primary vs best-GPTQ trên {ô × model × dataset}; họ 2 = KV methods vs KIVI-like; báo số ô cải thiện/giảm sau Holm. Biến thể thêm sau (kcal, sdc, gptqnoact, -rtx) đánh † trong bảng. **Quant: THIẾU.**

**L16. W/T/L theo CI hai phía, không theo ngưỡng điểm.**
- Bằng chứng: `H:research/reports/E37_OFFLINE_RECOUNT.md`: đếm theo ±0.005 điểm cho 49/26/16, theo CI cho 37/45/9.
- Áp dụng: bảng "tier thắng/hoà/thua GPTQ" dùng CI bootstrap (đã có trong analyze.py) để phân loại. **Quant: MỘT PHẦN** (có CI, chưa đếm W/T/L).

**L17. Báo kết quả âm "như đã chạy".**
- Bằng chứng: D20; `H:research/handoff_v4/03_KET_QUA_TIEU_CUC.md`; F80 TRACE NO-GO; V13 NO-GO; "Không làm nữa" lists.
- Áp dụng: tạo `Q:state/negative_results.md` (docs/06 nhắc nhưng chưa tồn tại): ví dụ C4 (tier advantage W3g128 −0.67 → −0.040 sau khi chữa GPTQ act_order) phải ghi là "phần lớn lợi ích ban đầu do baseline yếu". **Quant: THIẾU (file chưa có)**, LESSONS C4 có nội dung.

**L18. Kết quả quá tốt ⇒ audit rò rỉ / baseline yếu trước khi tin.**
- Bằng chứng: self-triggers trong `H:AGENTS.md`/ OPERATING_GUIDE: "too good ⇒ audit leakage; 3 inconclusive rounds ⇒ change diagnosis; bug ⇒ A##, invalid run, rerun"; F24 published-number audit.
- Áp dụng: Quant đã trải qua đúng điều này (C4). Biến thành quy tắc: ΔNLL < −0.1 nats ⇒ bắt buộc chạy diag baseline (act_order on/off, damp, fp32, desc_act, true-sequential) trước khi ghi finding. **Quant: CÓ (thực tế), THIẾU (quy tắc viết).**

**L19. Ba vòng không kết luận ⇒ đổi chẩn đoán, không đổi ngưỡng.**
- Bằng chứng: như L18; CCBF handoff §5 "make-or-break experiment".
- Áp dụng: nếu tier vs GPTQ hoà sau 3 cải tiến biến thể → dừng tinh chỉnh, chạy oracle headroom (L22). **Quant: THIẾU.**

### 1.D. Thống kê

**L20. Paired cluster bootstrap với đơn vị độc lập đúng, cờ few-cluster.**
- Bằng chứng: PROTOCOL: đơn vị = sequence nếu ≥10, nếu không = khối 50 frame; B=2000, seed 0; tỉ số sum/sum; resample đồng thời các descriptor cùng dataset (không giả độc lập).
- Áp dụng: Quant boot theo cửa sổ 2048 token (B=10000) — cửa sổ wt2 cắt từ một dòng văn bản liên tục → tương quan nhẹ; nên bootstrap theo **khối cửa sổ** (ví dụ 4 cửa sổ liền) hoặc theo **bài viết** wt2 (heading "= ... ="); C4 theo **tài liệu**. Khi gộp wt2+c4 phải resample đồng thời. **Quant: MỘT PHẦN.**

**L21. Gộp đa ô bằng DerSimonian–Laird + prediction interval + I².**
- Bằng chứng: `H:research/audit/stats_w1.py` (`dl_meta`), PHASE_A_STATISTICAL_AUDIT.
- Áp dụng: gộp ΔNLL qua ô bit×group trong một model và qua model; báo μ, CI, τ², I², PI. Nếu I² cao → lợi ích phụ thuộc chế độ (bit) → trình bày theo "regime map" như HMM §2. **Quant: THIẾU.**

**L22. Đo headroom bằng oracle trước khi tối ưu phương pháp.**
- Bằng chứng: 2×2 oracle emission vs oracle transition swap; `H:research/reports/R3_SYNTH.md` (synthetic exact oracle, locked predictions); CCBF: per-condition τ gần như bằng nhau ⇒ tiền đề không có ⇒ phương pháp ≈ baseline.
- Áp dụng: (a) **premise check**: đo phân tán độ nhạy theo hàng (Fisher/ΔNLL per row) — nếu gần đồng đều thì phân bổ không đều không thể thắng; (b) oracle allocation trên calib = cận trên; (c) proxy-validity (dự đoán vs đo, đã có `uniform_pred_points`, C1). **Quant: MỘT PHẦN** (C1 có, oracle allocation chưa).

**L23. Synthetic exact-oracle benchmark trước khi chuyển sang dữ liệu thật.**
- Bằng chứng: R3_SYNTH với dự đoán khoá; V13 NO-GO khi chuyển.
- Áp dụng: ma trận trọng số tổng hợp có độ nhạy hàng biết trước (Hessian chéo giả lập) → kiểm `tier_row_fisher` phục hồi phân bổ tối ưu waterfilling (lỗi so với lời giải giải tích). Rẻ (CPU), chặn bug. **Quant: THIẾU.**

**L24. Dose-response.**
- Bằng chứng: F13 (β* theo ρ), noise σ sweep.
- Áp dụng: lợi ích tier theo bpw (đã có "phase-transition view") + theo số mẫu calib (32→1024; E57 HMM là nghiên cứu lượng dữ liệu calibration) + theo mức không đồng nhất Fisher. **Quant: MỘT PHẦN.**

**L25. Seeds đúng nghĩa và ghép cặp.**
- Bằng chứng: PROTOCOL seed liệt kê; ICC/ANOVA một chiều cho phương sai seed.
- Áp dụng: Quant dùng `set_seed(0)`, `calib_c4(..., seed=0)` cố định (`Q:experiments/qlab/jobs.py` dòng 70–76) → **1 seed**. docs/04 yêu cầu ≥3 (≥5 main). Seed = seed chọn mẫu calib; mọi method dùng **cùng** seed (ghép cặp); báo Δ trung bình qua seed, CI kết hợp (bootstrap lồng: seed × khối). **Quant: THIẾU — ưu tiên cao.**

**L26. Kiểm thống kê trên trường hợp biên.**
- Bằng chứng: A55/A56 (1 nhóm, SE=0 → chia 0; sàn SE 1e-3).
- Áp dụng: unit test cho `boot`, `mcnemar`, DL, Holm: n=1, mọi Δ=0, NaN window, ô thiếu. **Quant: THIẾU.**

**L27. Báo cả thay đổi tương đối khi lợi ích tuyệt đối nhỏ; hiệu chỉnh trần.**
- Bằng chứng: H28 normalised gain g=Δ/(1−x); "relative error reduction".
- Áp dụng: báo "tỉ lệ khoảng cách đến bf16 được thu hẹp" = (NLL_gptq − NLL_tier)/(NLL_gptq − NLL_bf16). Chỉ số này ổn định qua bit hơn ΔNLL thô. **Quant: THIẾU.**

**L28. Thống kê theo dataset/họ, không đếm ô như độc lập.**
- Bằng chứng: handoff_v4/06 O10; `stats_e54` SE bảo thủ khi ô chung đơn vị.
- Áp dụng: 9 ô bit×group của một model dùng chung cửa sổ eval → không độc lập; claim cấp paper nên ở mức model×dataset, với ô là phân tích phụ. **Quant: THIẾU.**

**L29. Mô hình dự báo chế độ có kiểm chéo LODO.**
- Bằng chứng: H27 (cây depth-2 LODO vs majority), H2 hồi quy bậc hai + cluster bootstrap theo dataset.
- Áp dụng: dự báo "khi nào tier thắng" từ đặc trưng (bpw, group, độ lệch Fisher, kích thước model) với leave-one-model-out. Chỉ làm khi có ≥4 model. **Quant: THIẾU (tuỳ chọn).**

### 1.E. Baseline công bằng

**L30. Baseline hưởng lưới data-driven như phương pháp; mở rộng lưới khi chọn rơi vào biên.**
- Bằng chứng: A21–A26 (lưới hẹp, sai đơn vị), A25, A46, D31; R11 "flag when at grid edge, extend once".
- Áp dụng: GPTQ: act_order × damp {0.001, 0.01, 0.1} × true_sequential × static_groups; AWQ nếu có; chọn theo calib-holdout. Nếu chọn ở biên damp → mở rộng một lần. **Quant: MỘT PHẦN** (diag-gptq đã làm sau sự cố C4).

**L31. Baseline chạy trên CÙNG ô, cùng khối test, cùng phần cứng/dtype.**
- Bằng chứng: A84 (so sánh run khác phần cứng), A48 dung sai cross-platform 1e-6 rel.
- Áp dụng: chỉ so tier vs GPTQ trong cùng GPU/dtype (q4b-rtx ép fp16 — tốt); bảng phải có cột GPU/dtype; không trộn run T4 và RTX trong một Δ. **Quant: CÓ (một phần), cần cột provenance.**

**L32. Tái lập số công bố của baseline; nếu lệch thì tìm nguyên nhân.**
- Bằng chứng: F24 (thấp hơn công bố ~4–7 điểm → A33 độ phân giải input sai); A34 causal vs offline tách riêng.
- Áp dụng: bảng "GPTQ/AWQ PPL ở Qwen3 W4g128 của mình vs số công bố (GPTQ paper, AutoGPTQ, llm-compressor)" trong 0.1 PPL như docs/04. **Quant: MỘT PHẦN** (yêu cầu có trong docs/04, chưa có bảng).

**L33. Cùng ngân sách (byte/bpw/compute) cho các nhánh.**
- Bằng chứng: A43 fair-candidate equal-budget arms; learned vs structure equal-data.
- Áp dụng: byte ledger (`RUN_PLAN_V10` đã có) — kiểm bpw thực bao gồm scale/zero/metadata tier; GPTQ và tier cùng số mẫu calib và cùng seqlen; kcal (thêm calib) chỉ so với GPTQ cùng kcal. **Quant: MỘT PHẦN.**

**L34. Gắn cờ baseline chưa hiệu chỉnh / cấu hình chính thức vs đã hiệu chỉnh.**
- Bằng chứng: A44, casevpr vs casevpr_cal.
- Áp dụng: báo cả "GPTQ mặc định" và "GPTQ tốt nhất (calib-selected)". **Quant: MỘT PHẦN.**

**L35. Khảo sát baseline có phán quyết khả thi/giấy phép.**
- Bằng chứng: `H:research/reports/W8_BASELINES_SURVEY.md` (verdict A–D).
- Áp dụng: bảng QuIP#, AQLM, SqueezeLLM, OWQ, SpQR, SliM-LLM, mixed-precision (HAWQ-like), KIVI/KVQuant: code có sẵn?, chạy được trên T4/RTX?, cùng bpw?, verdict. **Quant: THIẾU** (docs/01_survey là khảo sát tài liệu, không phải khả thi chạy).

### 1.F. Ablation, cơ chế, chẩn đoán

**L36. Ablation ladder từ kết quả đã lưu, không chọn mới.**
- Bằng chứng: `H:research/reports/W9_ABLATION.md` V0→V7.
- Áp dụng: GPTQ → +row Fisher score → +tier waterfilling → +hai tầng (234) → +kcal; mỗi bậc một dòng ΔNLL, dùng đúng config đã khoá. **Quant: THIẾU** (có biến thể, chưa thành ladder).

**L37. Kiểm cơ chế: dự đoán đo được trước, so với thực.**
- Bằng chứng: THEORY T1 + dose-response F13; mechanistic predictor LODO R².
- Áp dụng: lý thuyết waterfilling dự báo ΔNLL theo phân bổ → R² giữa dự báo và đo qua ô (C1 đã làm) → đặt ngưỡng GO cho claim "proxy hợp lệ". **Quant: CÓ một phần (C1).**

**L38. Phân tích lỗi / failure analysis có cấu trúc.**
- Bằng chứng: T4.1 phân loại lỗi (lock-in 401, outage 1104, near-miss 910); `H:research/final/07_FAILURE_ANALYSIS.md` gồm cả lỗi quy trình.
- Áp dụng: khi tier thua: phân loại theo layer (attn vs mlp), theo hàng outlier, theo gsm8k token-level (lỗi số học vs format). **Quant: THIẾU.**

**L39. Bản đồ chế độ thay vì một con số trung bình.**
- Bằng chứng: `handoff_v4/05` §2 (lợi lớn/nhỏ/0 theo regime) và hệ quả: claim chính đặt ở regime phù hợp, các regime khác là giới hạn trung thực.
- Áp dụng: regime map: (W2 sụp, W3 vùng chuyển, W4 bão hoà) × (model nhỏ/lớn) × (g128/g32). Claim chính ở vùng W3. **Quant: MỘT PHẦN** (phase-transition view).

### 1.G. Registry, provenance, tái lập

**L40. Registry dạng jsonl là nguồn sự thật duy nhất.**
- Bằng chứng: `H:research/registry/runs.jsonl` (run_id, experiment_id, hypothesis_ids, dataset, seed, split, status, metrics, evidence_level, config_hash, code_sha, git_commit, remote_run_id, compute, artifacts, date_utc); `overlay.jsonl`; `current.jsonl` (`H:research/audit/current_view.py`).
- Áp dụng: `Q:experiments/results/registry.jsonl` sinh khi merge job: thêm `code_sha` (hash `qlab/*.py`), `config_hash`, `gpu`, `dtype`, `seed`, `status`. Hiện Quant có `results/<job>/results.jsonl` + `results_tables.json` — gần đủ nhưng thiếu code_sha/status/hypothesis_id. **Quant: MỘT PHẦN.**

**L41. Overlay thay vì xoá; run lỗi giữ với status invalid/superseded.**
- Bằng chứng: ISSUES A## liên kết run invalid; overlay {run_id, status_override, superseded_by, reason, issue}.
- Áp dụng: run gptq có act_order lỗi (trước C4) đánh `superseded`, lý do "C4/A-xx". Không xoá khỏi `results/`. **Quant: THIẾU** (hiện cơ chế "tag đầu tiên thắng" trong analyze.py dòng 88–92 ngầm loại bỏ trùng mà không ghi lý do).

**L42. Lưu thống kê đủ (sufficient statistics) để tính lại mọi kiểm định.**
- Bằng chứng: A45 blockstats.npz.
- Áp dụng: Quant đã lưu `nll_<tag>.pt` theo cửa sổ — **CÓ**. Bổ sung lưu id tài liệu/bài cho cluster bootstrap (L20).

**L43. Bảng sinh từ registry, không gõ tay.**
- Bằng chứng: `make_*.py`, `make_all_results.py`.
- Áp dụng: `RESULTS_V10.md` tự sinh — **CÓ**. Thêm: README/paper table cũng sinh từ `results_tables.json`.

**L44. Kiểm hợp nhất (consolidation check).**
- Bằng chứng: A53: #rows = #jobs, so byte thư mục run, git_commit = commit lock.
- Áp dụng: script kiểm: mọi job trong `make_plan.py` có results; không job thừa; commit chạy = commit protocol. **Quant: THIẾU.**

**L45. Tái lập bit-identical / dung sai rõ ràng (R0).**
- Bằng chứng: R0: R@1 giống hệt, NLL rel ≤1e-5; cross-platform 1e-6 (A48).
- Áp dụng: chạy lại 1 ô (Qwen3-1.7B W3g128 GPTQ) trên phiên mới → PPL khớp ≤1e-4 rel cùng GPU; ghi dung sai giữa T4 và RTX. **Quant: THIẾU.**

**L46. Provenance thiếu phải ghi rõ khi trích dẫn.**
- Bằng chứng: A36 (195 run `git_commit = nogit`).
- Áp dụng: run V10 cũ không có code_sha → gắn `[R]` khi đưa vào paper hoặc chạy lại. **Quant: THIẾU.**

**L47. Cách ly output bị nhiễm.**
- Bằng chứng: A95 quarantine.
- Áp dụng: run OOM-giữa-chừng / chạy với code đã sửa giữa wave → chuyển `results/_quarantine/`. **Quant: THIẾU.**

**L48. Canary + known-answer test cho scorer.**
- Bằng chứng: A88.
- Áp dụng: bf16 Qwen3-1.7B PPL wt2 phải bằng số tham chiếu (±0.01); gsm8k scorer chạy trên 5 đáp án chuẩn đã biết; mỗi wave mở đầu bằng canary. **Quant: MỘT PHẦN.**

**L49. MANIFEST SHA-256 tài liệu chuẩn.**
- Bằng chứng: `H:MANIFEST.md`, `H:handoff/Process/build_manifest.py`.
- Áp dụng: Quant release đã có sha256 cho artifact; thêm cho docs khoá (protocol, claim matrix). **Quant: MỘT PHẦN.**

### 1.H. Quy trình phiên và tài liệu sống

**L50. STATE cập nhật cuối mỗi phiên: 3 việc tiếp theo + blocker.**
- Bằng chứng: `H:research/STATE.md`, STATE_HISTORY.
- Áp dụng: `Q:state/STATUS.md` (cập nhật 2026-12-05, cũ) và `state/budget.md` (0 GPU-giờ, sai) → cập nhật mỗi phiên; lịch sử chuyển sang `state/STATUS_HISTORY.md`. **Quant: MỘT PHẦN (cũ).**

**L51. DECISIONS có bằng chứng và phương án bị bác.**
- Bằng chứng: D01–D50 gồm quyết định người dùng (D28 chọn phương án nhanh hơn, D36 >2 ô → Kaggle, D37 đừng ngại hỏi, D38 tốc độ).
- Áp dụng: `state/decision_log.md` mới D-001..D-003; ghi lại các quyết định ngầm của V10 (thêm gptqnoact, kcal, q4b-rtx fp16, sdc follow-up) kèm lý do và "thêm sau khi thấy kết quả: có/không". **Quant: MỘT PHẦN.**

**L52. ISSUES ledger liên kết run bị vô hiệu.**
- Bằng chứng: ISSUES A01–A99 (FIXED/OPEN/MITIGATED/DOCUMENTED/N/A + bằng chứng).
- Áp dụng: `LESSONS_LEARNED.md` A1–A21 là bài học kỹ thuật; thiếu cột "run bị ảnh hưởng / trạng thái". Thêm `state/issues.md`. **Quant: MỘT PHẦN.**

**L53. FINDINGS có mức bằng chứng.**
- Bằng chứng: F01–F81 với [V]/[S]/[P]/[R]/[H]/[L].
- Áp dụng: tạo `state/findings.md`: ví dụ "F-01 [S] tier W3g128 Qwen3-1.7B ΔNLL −0.040 [CI] vs best GPTQ (dev cells, 1 seed)". **Quant: THIẾU.**

**L54. HYPOTHESES có tiêu chí ủng hộ/bác bỏ và run ID.**
- Bằng chứng: `H:research/HYPOTHESES.md` bảng (ID, phát biểu, support, refute, status [H]/[S+]/[S−]/[V+]/[~], run IDs).
- Áp dụng: `Q:state/hypotheses/` rỗng; templates/hypothesis_card.md có sẵn → điền ít nhất H-tier, H-proxy, H-KV-SD, H-kcal. **Quant: THIẾU.**

**L55. Handoff hợp nhất một file, thay bản cũ, lưu trữ bản cũ.**
- Bằng chứng: `H:handoff/HANDOFF_V10.md` (Part 0 mới, 1 khoa học, 2 vận hành, 3 resume, 4 đánh giá A* + hướng đi cần duyệt); archive_2026-12-0x.
- Áp dụng: Quant có nhiều file rời (RUN_PLAN_V10, RESULTS_V10, KV_SD_MECHANISM, LESSONS, integration plan) → tạo `HANDOFF_Vn.md` theo cấu trúc 5 phần. **Quant: THIẾU.**

**L56. "Không làm nữa" và câu hỏi mở tự phê bình.**
- Bằng chứng: HANDOFF_V10 Part 4; handoff_v4/06 bảng O1–O14 (mức độ, việc, chi phí).
- Áp dụng: liệt kê hướng đã kill (ví dụ biến thể tier không vượt GPTQ sau C4) để phiên sau không lặp lại. **Quant: THIẾU.**

**L57. Plan wave có cấu trúc: đánh giá A* → danh mục ý tưởng (gate, chi phí, ★ chạy ngay) → bảng triển khai → quy tắc quyết định.**
- Bằng chứng: `H:ke_hoach/KE_HOACH_V10.md`..`V12.md`.
- Áp dụng: RUN_PLAN_V11 theo đúng khung này. **Quant: MỘT PHẦN** (RUN_PLAN_V10 có predictions + limitations).

**L58. Tạm dừng review code độc lập trước wave đầy đủ.**
- Bằng chứng: D19.
- Áp dụng: trước mỗi wave >10 GPU-giờ: một subagent review `qlab/jobs.py` diff + chạy smoke 1 ô. **Quant: THIẾU (quy tắc).**

**L59. Đợt đầu nhỏ để đo chi phí trước đợt lớn; hiệu chỉnh mô hình chi phí.**
- Bằng chứng: handoff_v4/06 O13; A57/A98 cost model; RESOURCE_LEDGER.
- Áp dụng: `state/budget.md` ghi GPU-giờ thực theo job (đọc từ log), so với ước lượng `make_plan.py`. **Quant: THIẾU (budget cũ).**

**L60. Quyết định hướng/kill cần người dùng duyệt; agent chỉ đề xuất.**
- Bằng chứng: HANDOFF Part 4 "proposals need user approval"; handoff_v4/06 §C.
- Áp dụng: docs/06 đã quy định user xác nhận Kill — **CÓ**. Bổ sung: mục "Quyết định cần người dùng" ở cuối mỗi handoff.

**L61. Staging file rõ ràng, không `git add -A`.**
- Bằng chứng: A77.
- Áp dụng: kết quả lớn (`nll_*.pt`) không vào git; stage theo danh sách. **Quant: kiểm lại.**

**L62. Prompt mẫu cho phiên mới + thứ tự đọc có thời lượng.**
- Bằng chứng: `handoff_v4/00_HUONG_DAN_DOC.md` §1, §4, §5 (kiểm tra đầu tiên: test + tái lập 1 ô với số kỳ vọng).
- Áp dụng: `Q:READ_ME_FIRST.md` với: thứ tự đọc, prompt mẫu, "kiểm tra đầu tiên: chạy canary bf16 PPL = X". **Quant: MỘT PHẦN** (docs/06).

### 1.I. Viết paper và novelty

**L63. Claim–evidence matrix có cột "được phép viết?".**
- Bằng chứng: `H:research/final/09_CLAIM_EVIDENCE_MATRIX.md` (câu hỏi, bằng chứng run_id, mức [S]/[V], ghi chú được phép viết).
- Áp dụng: `state/claim_sheet.md` (docs/05 nhắc, chưa có). **Quant: THIẾU.**

**L64. Novelty matrix + mức xác minh tài liệu; "vắng bằng chứng ≠ mới".**
- Bằng chứng: `H:research/NOVELTY.md` (closest prior art / giống / mới / verdict); mức [F] full text, [A] abstract, [L] listing; ✓/○/⚠ (⚠ không dùng làm bằng chứng); ~25 truy vấn; kiểm forward-citation trước nộp; danh sách "claims cần tránh" và "claims dùng 'to our knowledge'".
- Áp dụng: tier_row_fisher gần SliM-LLM, OWQ, SqueezeLLM, HAWQ-V2/V3, BitStack, mixed-precision GPTQ variants → bảng novelty với mức xác minh. **Quant: MỘT PHẦN** (docs/01_survey, 01b; thiếu mức xác minh và verdict).

**L65. Tự đánh giá venue + bảng câu hỏi reviewer có mức độ.**
- Bằng chứng: `H:ke_hoach/KE_HOACH_V10.md` (bảng R1–R6 mức "Chặn/Nặng/Vừa", ví dụ R1 prior art); `H:research/final/10_NEXT_RESEARCH_ROADMAP.md`; handoff_v4/05 §7 liệt kê điểm reviewer sẽ tấn công.
- Áp dụng: dùng `templates/reviewer_checklist.md` sinh bảng R1..Rn: "baseline GPTQ yếu?", "chỉ 1 seed?", "chọn biến thể trên test?", "chỉ 2 model Qwen?", "bpw thực tính metadata?". **Quant: MỘT PHẦN.**

**L66. Giới hạn viết trước khi có kết quả.**
- Bằng chứng: RUN_PLAN_V10 §6 của chính Quant; HMM 03 §B.
- Áp dụng: **CÓ** — giữ.

**L67. Lý thuyết có mục "phạm vi: định lý nói gì và không nói gì".**
- Bằng chứng: `H:CCBF_methodology.md` Remarks (non-degeneracy N; homogeneous error không tăng theo T; asymptotic).
- Áp dụng: định lý waterfilling: điều kiện (độ nhạy không đồng nhất, xấp xỉ bậc hai, độc lập hàng) và khi nó suy biến về uniform (= GPTQ). **Quant: kiểm lại docs/03_deep_dives.**

**L68. Tiền đề của phương pháp phải được đo trước (make-or-break).**
- Bằng chứng: `H:HANDOFF_CCBF.md` §5: τ theo điều kiện gần như bằng nhau → CCBF ≈ fixed; "one experiment decides whether it lives".
- Áp dụng: thống kê phân tán Fisher theo hàng/layer cho mỗi model; nếu hệ số biến thiên nhỏ ở model X → dự đoán tier ≈ GPTQ ở X (viết trước). **Quant: THIẾU.**

**L69. Mỗi thành phần phải "trả tiền" (ablation logic table).**
- Bằng chứng: CCBF_methodology §9.
- Áp dụng: bảng thành phần tier (score, số tier, waterfilling, kcal) và "bỏ đi mất gì" + ablation đo. **Quant: THIẾU.**

### 1.J. Bổ sung (KE_HOACH_THUC_THI v1.1)

**L70. Chặn truy cập test bằng code, không bằng lời hứa.**
- Bằng chứng: `H:research/reports/KE_HOACH_THUC_THI_v1.1_BO_SUNG.md` §B0.3: trong hàm chọn, `Episode.rows("test")` bị monkeypatch để raise; test `test_no_test_access`.
- Áp dụng: hàm chọn biến thể/baseline trong `analyze.py` chỉ nhận dict calib; unit test truyền object mà truy cập khoá `wikitext2`/`c4` test sẽ raise. **Quant: THIẾU.**

**L71. Ma trận calibration lưu một lần; mọi bộ chọn là phép tính hậu kỳ; test chạy một lần cho cấu hình được chọn.**
- Bằng chứng: cùng file §B0.1 (`calib_matrix.npz`: NLL theo cấu hình × sequence calib; selector S1–S4 tính trên ma trận).
- Áp dụng: lưu `calib_matrix` = NLL calib-holdout của mọi (tag × ô × seed); chọn variant/GPTQ config trên đó; chỉ cấu hình được chọn (và baseline) mới tính trên test cho bảng chính. **Quant: THIẾU.**

**L72. Lưới khai báo một chỗ, băm vào protocol lock; siêu tham số lồng không chọn ở bước hai trên cùng dữ liệu.**
- Bằng chứng: §B0.2 (`grids.py` → `protocol_lock.json`); A41.
- Áp dụng: `TIER_VARIANTS`, `TARGETS`, lưới GPTQ trong `make_plan.py` → hash vào protocol; không chọn kcal/damp lần hai trên cùng tập đã chọn variant. **Quant: MỘT PHẦN** (lưới đã tập trung trong make_plan.py, chưa băm/khoá).

---

## 2. TEMPLATES (dán trực tiếp)

### 2.1 Protocol / pre-registration (một addendum)

```
# PROTOCOL vX.Y — <tên wave>
Locked: <ngày UTC>, commit <sha> — TRƯỚC khi đọc bất kỳ kết quả nào của wave này.
Đã nhìn trước khi lock (disclosure): <danh sách ô/run; "chỉ kiểm code" hoặc "đã thấy số">.

1. Câu hỏi khoa học: ...
2. Primary method (1 tag): ...          Primary baseline: best-GPTQ chọn theo <calib-holdout|cố định>.
3. Primary metric: ΔNLL (nats/token) wt2 test; secondary: c4 val, gsm8k EM, PPL.
4. Ô: model × {w2,w3,w4} × {g128,g64,g32}; seeds calib: {0,1,2}; tổng n = ...
5. Đơn vị bootstrap: <khối k cửa sổ | bài | tài liệu>; B=2000; rng seed 0; ghép cặp; few-cluster nếu <10 đơn vị.
6. Quy tắc GO: ΔNLL<0 trên ≥⌈2n/3⌉ ô VÀ không ô nào ΔNLL>+0.005. STOP: mean≥0 và <n/3 ô âm. Còn lại NO-GO.
   NI (nếu có): cận trên một phía 95% < +δ, δ=...
7. Họ Holm: {…}; α=0.05.
8. Dự đoán (kể cả control): random-tier ≈ uniform (|Δ vs GPTQ|≤…); shuffled-Fisher mất ≥…% lợi ích; oracle ≤ …
9. Quy tắc loại trừ / collapsed regime: ...
10. Job lỗi: chạy lại y hệt 1 lần; vẫn lỗi = failure (không bỏ). Ô thiếu liệt kê.
11. Không đọc kết quả từng phần; phân tích khi đủ #jobs = ...
12. Post-hoc: mọi phân tích ngoài mục này đánh † (chẩn đoán).
Errata: ERRATUM-1 (<ngày>, trước/sau khi đọc kết quả; quy tắc đổi? không) ...
```

### 2.2 Decision log entry

```
## D-0NN — <tiêu đề>  (<ngày>, người quyết: user|agent-đề xuất)
Bối cảnh: ...
Quyết định: ...
Bằng chứng: run_id/F-ID ...
Phương án bị bác + lý do: ...
Đưa ra sau khi thấy kết quả? có/không (nếu có: hệ quả → đánh † cho các run liên quan)
Ảnh hưởng: protocol/plan/ngân sách ...
Điều kiện xem lại: ...
```

### 2.3 Issue entry

```
## A-0NN — <tiêu đề>  [FIXED|OPEN|MITIGATED|DOCUMENTED|N/A]
Phát hiện: <ngày, cách phát hiện>
Mô tả / nguyên nhân gốc: ...
Run bị ảnh hưởng: <run_ids> → status: invalid|superseded (overlay ghi ngày)
Sửa: commit <sha>; test thêm: ...
Ảnh hưởng tới claim: <F-ID nào phải hạ mức/thu hồi>
Bài học (quy tắc mới): ...
```

### 2.4 Hypothesis card

```
## H-NN — <phát biểu một câu, có hướng>
Mức: [H] | [S+] | [S−] | [V+] | [~]
Cơ chế giả định: ...
Dự đoán định lượng (viết trước): ...
Tiêu chí ủng hộ: ...            Tiêu chí bác bỏ: ...
Thí nghiệm / ô / chi phí: ...
Control: ...
Kết quả: run_ids ... → kết luận, ngày
```

### 2.5 Claim–evidence matrix

```
| # | Claim (nguyên văn định viết) | Bằng chứng (run_id / F-ID) | Mức | Thống kê (Δ, CI, Holm) | Phạm vi (model/bit/dataset) | Được phép viết? (có / có với "to our knowledge" / chỉ là giới hạn / không) | Cách diễn đạt an toàn |
```

### 2.6 Failure analysis

```
## FA-NN — <hiện tượng>
Ô / run: ...
Phân loại lỗi (định lượng): <ví dụ: % NLL tăng do attn vs mlp; hàng outlier; token loại nào>
Giả thuyết nguyên nhân → kiểm tra đã làm → kết quả
Lỗi quy trình liên quan (nếu có): ...
Hệ quả cho claim / regime map: ...
```

### 2.7 Handoff doc

```
# HANDOFF_Vn (<ngày>) — thay thế Vn-1 (đã chuyển archive_<ngày>/)
Part 0 — Mới trong phiên này (≤15 dòng) + không còn job chạy? (có/không, danh sách)
Part 1 — Khoa học: tích cực (run_id, mức), tiêu cực, regime map, giả thuyết mở
Part 2 — Vận hành: cách chạy lại, tài khoản/GPU, chi phí đo được, bảo mật
Part 3 — Trạng thái & resume: STATE, 3 việc tiếp theo, blocker, kiểm tra đầu tiên (canary + số kỳ vọng)
Part 4 — Đánh giá A* (tự phê bình), hướng đề xuất (cần user duyệt), "Không làm nữa"
Phụ lục: thứ tự đọc + prompt mẫu cho phiên mới; quyết định cần người dùng
```

### 2.8 Plan wave

```
# KE_HOACH_Vn
1. Đánh giá A* hiện tại (điểm yếu reviewer, mức độ Chặn/Nặng/Vừa)
2. Danh mục ý tưởng: | ID | câu hỏi | gate vào | GO/KILL | chi phí GPU-h/CPU-h | giá trị | ★ chạy ngay |
3. Bảng triển khai: | job | ô | GPU/dtype | tài khoản | ước lượng phút | phụ thuộc |
4. Quy tắc quyết định sau wave (trỏ PROTOCOL vX.Y §6)
5. Hard stops: ngân sách tối đa; dừng khi ...; review code độc lập trước khi chạy đầy đủ
```

---

## 3. Bộ công cụ thống kê (công thức, tham số, áp dụng ΔNLL/accuracy)

### 3.1 Paired cluster bootstrap
- Dữ liệu: với mỗi đơn vị u (khối cửa sổ / bài / tài liệu): tổng NLL và số token cho method A và B: (S_A,u, S_B,u, n_u).
- Ước lượng tỉ số (đúng cho trung bình theo token): Δ = Σ_u S_B,u/Σ_u n_u − Σ_u S_A,u/Σ_u n_u.
- Resample đơn vị có hoàn lại (cùng chỉ số cho A và B), B=2000 (HMM) — Quant dùng 10000, giữ được; rng seed 0.
- CI: percentile 2.5/97.5; NI: phân vị một phía 95% (thứ 95 cho ΔNLL vì dấu dương = xấu).
- Few-cluster: <10 đơn vị → cờ, báo kèm.
- Nhiều dataset/seed cùng một ô: resample **đồng thời** (cùng chỉ số đơn vị của các descriptor/seed) rồi lấy trung bình, tránh giả độc lập.
- Accuracy (gsm8k): đơn vị = câu hỏi; Δ = mean(correct_B − correct_A); kèm McNemar exact (đã có).

### 3.2 DerSimonian–Laird (gộp qua ô/model)
```
se_i = max(se_i, 1e-3)      # sàn (A56); với ΔNLL nên dùng sàn ~1e-4 nats
w_i = 1/se_i^2 ; fe = Σw_i est_i / Σw_i
Q = Σ w_i (est_i − fe)^2
τ² = max(0, (Q − (k−1)) / (Σw − Σw²/Σw))
w*_i = 1/(se_i² + τ²) ; μ = Σw* est / Σw* ; sm = sqrt(1/Σw*)
CI = μ ± 1.96·sm ; I² = max(0,(Q−(k−1))/Q)
PI = μ ± t_{0.975,k−2} · sqrt(τ² + sm²)
```
- Kèm trung bình không trọng số với CI t và đếm +/0/− theo CI.
- se_i lấy từ bootstrap: (hi−lo)/3.92.
- Lưu ý: các ô cùng model dùng chung cửa sổ eval → không độc lập; gộp cấp model trước (hoặc SE bảo thủ = trung bình SD của các ô, như `stats_e54`), rồi DL qua model.

### 3.3 Holm
```
p_i từ CI: SE=(hi−lo)/3.92 ; z=est/SE ; p=erfc(|z|/√2)
sắp p tăng dần; i=0..m−1: significant nếu p_(i) ≤ α/(m−i), dừng ở lần đầu không thoả; α=0.05
báo: #cải thiện, #xấu đi có ý nghĩa trong họ
```

### 3.4 W/T/L theo CI hai phía
- Thắng: CI hoàn toàn < 0 (ΔNLL); thua: CI hoàn toàn > 0; còn lại hoà. Không dùng ngưỡng điểm ±δ cho đếm.

### 3.5 Quy tắc GO và NI (xem 2.1 §6)
- δ đề xuất: 0.005 nats cho ΔNLL (≈0.5% PPL); 1.0 điểm EM cho gsm8k (với n=1319, SE ≈ 1.3 điểm → NI một phía chỉ chặt nếu ghép cặp; dùng McNemar/bootstrap ghép cặp).

### 3.6 Khác
- **Seed**: phương sai thành phần (ICC một chiều ANOVA) giữa seed calib vs giữa cửa sổ; nếu ICC seed nhỏ → 3 seed đủ.
- **Normalised gain**: g = (NLL_GPTQ − NLL_tier)/(NLL_GPTQ − NLL_bf16) ∈ (−∞,1]; ổn định qua bpw.
- **Hồi quy chế độ** (H2): ΔNLL ~ a + b·x + c·x² + FE(model), x = NLL_GPTQ − NLL_bf16 (độ khó ô); CI bằng cluster bootstrap theo model.
- **LODO predictor** (H27): cây depth-2 dự báo "tier thắng" vs baseline đa số, leave-one-model-out; GO nếu vượt majority.
- **Phi coefficient** giữa lỗi gsm8k hai method; **Spearman** cho dose-response (calib size, Fisher CV).
- **Proxy validity**: R² dự báo-vs-đo qua ô; GO ≥0.5, STOP <0.3 (ngưỡng HMM LODO R²).

---

## 4. GAPS ƯU TIÊN (xếp theo tác động lên chất lượng paper)

1. **Chọn "best tier variant" trên test** (`analyze.py` 124–127) → thiên vị cho phương pháp. Cố định primary variant trong protocol hoặc chọn trên calib-holdout; bảng hiện tại đánh †; lưu calib_matrix và chặn truy cập test bằng code. (L07, L70, L71) — *Chặn*.
2. **Chỉ 1 seed calibration** (`jobs.py` set_seed(0), calib seed=0) trong khi docs/04 yêu cầu ≥3/≥5. Chạy 3 seed cho ô chính (W3g128, W2g128, W4g128 × 2 model). (L25) — *Chặn*.
3. **Chưa có giao thức khoá + tập xác nhận chưa nhìn**: toàn bộ ô V10 là dev. Khoá PROTOCOL rồi chạy confirmation trên model/dataset mới. (L01, L03, L09) — *Chặn*.
4. **Baseline**: bảng tái lập số công bố GPTQ/AWQ, lưới GPTQ chọn theo calib, thêm ít nhất 1 baseline mixed-precision cạnh tranh (SliM-LLM/OWQ/HAWQ-style) cùng bpw thực. (L30–L35) — *Nặng*.
5. **Thống kê cấp paper**: Holm theo họ, DL gộp qua model, W/T/L theo CI, cluster bootstrap theo bài/tài liệu. (L15, L16, L20, L21, L28) — *Nặng*.
6. **Controls & headroom**: random-tier, shuffled-Fisher, oracle allocation, premise check (phân tán Fisher), synthetic exact-oracle. (L04, L22, L23, L68) — *Nặng*.
7. **Hồ sơ sống trống/cũ**: `state/hypotheses/`, `state/experiments/` rỗng; `state/negative_results.md`, `state/claim_sheet.md` chưa có; STATUS/budget cũ. (L17, L50, L53, L54, L63) — *Vừa* (nhưng rẻ).
8. **Registry + overlay + code_sha + consolidation check + R0 tái lập**. (L40, L41, L44, L45, L46) — *Vừa*.
9. **Ghi nhãn post-hoc** cho kcal, sdc, gptqnoact, -rtx; decision log cho chúng. (L15, L51) — *Vừa*.
10. **Collapsed regime rule** cho W2 + normalised gain + regime map. (L11, L27, L39) — *Vừa*.
11. **Novelty matrix có mức xác minh + claims cần tránh**; bảng reviewer R1..Rn. (L64, L65) — *Vừa*.
12. **Ablation ladder + bảng "thành phần trả tiền" + failure analysis**. (L36, L38, L69) — *Vừa*.
13. **Quy trình**: không đọc kết quả từng phần, review code độc lập trước wave lớn, canary mỗi wave, handoff hợp nhất. (L08, L48, L55, L58) — *Nhẹ*.

---

## 5. FILE NÊN COPY NGUYÊN VĂN (ngoài những gì đã có trong `experiments/hmm_ref/`)

Gợi ý đích: `Q:experiments/hmm_ref/method/` (giữ nguyên tên). Kiểm secret: `git grep -E "KGAT_[A-Za-z0-9]{8,}"` trên HEAD = **0 kết quả**; `KGAT_` chỉ xuất hiện trong câu cảnh báo bảo mật của handoff. Không có `api_key`/token thật trong các file dưới. **Cảnh báo riêng tư**: `HANDOFF_V10.md`, `AGENTS.md`, `handoff_v4/00` chứa tên tài khoản Kaggle cá nhân và đường dẫn `$SP/secrets/accounts.tsv`; `HANDOFF_CCBF.md` nêu đường dẫn token `~/.kaggle/access_token` (không có giá trị) — nếu copy, lược tên tài khoản.

| File (H:) | Lý do một dòng |
|---|---|
| `research/PROTOCOL.md` | Mẫu thực tế của protocol khoá theo commit, addenda, errata, disclosure, GO/NI rules. |
| `research/HYPOTHESES.md` | Định dạng bảng giả thuyết với tiêu chí ủng hộ/bác bỏ và run ID. |
| `research/ISSUES.md` | Định dạng ledger lỗi gắn run invalid/superseded; nhiều lỗi phương pháp áp dụng chung. |
| `research/DECISIONS.md` | Định dạng quyết định có bằng chứng, phương án bác, quyết định của người dùng. |
| `research/NOVELTY.md` | Mẫu novelty matrix với mức xác minh tài liệu và claims-to-avoid. |
| `research/final/05_STATISTICAL_ANALYSIS.md` | Mẫu chương thống kê (bootstrap cụm, DL, Holm) viết cho paper. |
| `research/final/06_RELATED_WORK_AND_NOVELTY.md`, `11_NOVELTY_V1_T2.md` | Mẫu related work + novelty có mức xác minh. |
| `research/final/07_FAILURE_ANALYSIS.md` | Failure analysis có phân loại lỗi định lượng + lỗi quy trình. |
| `research/final/09_CLAIM_EVIDENCE_MATRIX.md` | Claim–evidence matrix với run_id và mức bằng chứng. |
| `research/final/01_RESEARCH_AUDIT.md`, `08_PAPER_OUTLINE.md`, `10_NEXT_RESEARCH_ROADMAP.md` | Audit nghiên cứu, outline paper gắn bằng chứng, roadmap có gate. |
| `research/reports/KE_HOACH_THUC_THI_v1.1_BO_SUNG.md` (§B0, bảng rủi ro) | Calib-matrix + selector hậu kỳ, lưới băm vào protocol_lock, chặn truy cập test bằng code. |
| `research/reports/PHASE_A_AUDIT.md` | Checklist audit toàn dự án trước khi viết. |
| `research/reports/PHASE_A_STATISTICAL_AUDIT.md` | Audit thống kê: đơn vị độc lập, few-cluster, gộp, đa so sánh. |
| `research/reports/PHASE_A_HYPOTHESIS_REVIEW.md` | Mẫu rà soát trạng thái giả thuyết sau một giai đoạn. |
| `research/reports/HOLM.md` | Cách trình bày kết quả Holm theo họ. |
| `research/reports/E37_OFFLINE_RECOUNT.md` | Ví dụ W/T/L theo CI thay ngưỡng điểm (thay đổi kết luận). |
| `research/reports/W9_ABLATION.md` | Ablation ladder từ kết quả đã lưu. |
| `research/reports/W8_BASELINES_SURVEY.md` | Khảo sát baseline có verdict khả thi/giấy phép. |
| `research/reports/R3_SYNTH.md` | Mẫu synthetic exact-oracle với dự đoán khoá. |
| `research/stats_holm.py` | Holm từ CI, tái sử dụng ngay cho ΔNLL. |
| `research/audit/stats_w1.py` | `dl_meta` (DL + PI + I² + sàn SE) và bootstrap theo cụm. |
| `research/audit/family_contrasts.py` | Tương phản theo họ giả thuyết. |
| `research/audit/current_view.py` | Dựng current view từ registry + overlay. |
| `research/audit/h27_regime.py`, `research/audit/v8_d4_law.py` | Mẫu LODO regime predictor / kiểm luật cơ chế. |
| `research/registry/current.jsonl` (chỉ 3 dòng đầu làm mẫu schema) | Schema run registry. |
| `handoff/Process/build_manifest.py`, `build_ledger.py` | MANIFEST SHA-256 tài liệu chuẩn; ledger tài nguyên tự sinh. |
| `handoff/HANDOFF_V10.md` | Mẫu handoff hợp nhất 5 phần (lược tên tài khoản). |
| `handoff/Process/OPERATING_GUIDE.md` | Vòng lặp phiên, self-triggers, quy tắc STATE. |
| `ke_hoach/KE_HOACH_V10.md`..`V12.md` (V10 có bảng rủi ro reviewer R1–R6 mức Chặn/Nặng/Vừa) | Mẫu plan wave (A* review → idea catalogue → triển khai → quy tắc quyết định). |
| `research/handoff_v4/00_HUONG_DAN_DOC.md`, `05_SUY_LUAN.md`, `06_VAN_DE_MO_VA_DE_XUAT.md` | Mẫu thứ tự đọc + prompt, regime map/diễn giải có nhãn, bảng việc mở có chi phí. |
| `AGENTS.md` | Quy tắc bằng chứng và self-triggers ngắn gọn cho agent (lược tên tài khoản). |
| `CCBF_methodology.md` (§8 Remarks, §9, §10) | Mẫu "phạm vi định lý" và bảng "mỗi thành phần trả tiền". |
| `HANDOFF_CCBF.md` §0, §5 | Mẫu phán quyết trung thực + make-or-break experiment (lược đường dẫn token). |
