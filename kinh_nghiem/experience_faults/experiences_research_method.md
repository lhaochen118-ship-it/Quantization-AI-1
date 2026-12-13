# Lỗi đã mắc — Phương pháp nghiên cứu: protocol, thống kê, baseline, novelty

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 37 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (10 mục)

### HMMREF-L4 — Lỗi của phiên HMM 27/11: baseline không được hưởng cùng thông tin dữ liệu
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 4 · 27/11/2026
- **Chuyện gì xảy ra:** A21 SeqSLAM contrast enhancement phá peak trên bản đồ dày; A22 lấy mẫu hard-negative không trọng số làm lệch LLR; A23 sai đơn vị vị trí khi stride > 1; A24 oracle-motion NaN trên nordseg; A25 lưới kernel cố định không phủ tốc độ 4Seasons (baseline bị thiệt) → mọi ô E18 được chạy lại cùng giao thức; A26 tốc độ phải đo theo toạ độ bản đồ (lần sửa đầu dùng nearest-node gây nhảy trên vòng lặp → sụp đổ LV; đã thay bằng tỉ lệ arc-length cục bộ).
- **Quy tắc:** Mọi baseline phải được hưởng cùng thông tin dữ liệu (data-driven grid) như phương pháp đề xuất.
- Xem thêm: HMMREF-R1, HMMREF-Q3

### HMMREF-R1 — Siêu tham số/đơn vị sai làm baseline hoặc phương pháp bị thiệt (A21–A26 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R1 · 28/11/2026
- **Chuyện gì xảy ra:** Lưới siêu tham số cố định và đơn vị vị trí/tốc độ sai làm một bên so sánh bị thiệt.
- **Quy tắc:** Mọi lưới siêu tham số phủ dải dữ liệu thực (data-driven grid); đơn vị vị trí/tốc độ kiểm bằng assert trên calibration.

### HMMREF-R11 — Trọng số chọn ở biên lưới (I30, 2 lần)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R11 · 28/11/2026
- **Chuyện gì xảy ra:** Trọng số chọn trên calibration rơi vào biên lưới hai lần.
- **Quy tắc:** Mọi tham số chọn trên calibration phải báo cờ `edge` nếu nằm ở biên lưới; biên → mở rộng lưới MỘT lần, ghi rõ, đánh dấu run cũ superseded.

### HMMREF-R12 — Thành phần geometry bị β tempering của HMM làm yếu đi (I30)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R12 · 28/11/2026
- **Chuyện gì xảy ra:** Bằng chứng geometry đưa vào emission bị β tempering làm yếu đi, làm sai thang đo của trọng số.
- **Quy tắc:** Bằng chứng ngoài appearance đưa vào emission phải ghi rõ có/không bị temper (thang đo của trọng số).

### HMMREF-R13 — HMM tệ hơn ảnh đơn khi descriptor quá yếu (A32 của HMM, MSLS-sf DINOv2)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R13 · 28/11/2026
- **Chuyện gì xảy ra:** Trên đồ thị không gian với descriptor yếu (MSLS-sf DINOv2), HMM cho kết quả tệ hơn ảnh đơn.
- **Quy tắc:** Bộ chọn trên calibration phải có lựa chọn suy biến an toàn (leak lớn ≈ ảnh đơn); thay đổi này áp dụng đồng loạt và chạy lại toàn bộ.

### QL-A23 — Chọn biến thể trên chính tập test
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A23 (phát hiện khi đối chiếu PROTOCOL của HMM)
- **Chuyện gì xảy ra:** `analyze.py` từng chọn "best tier variant" theo PPL wt2 rồi báo cáo luôn trên wt2 → selection bias có lợi cho phương pháp. Sửa: chọn trên C4 (tách biệt), báo cáo wt2; best-GPTQ giữ chọn trên wt2 (bất lợi cho ta = bảo thủ). Qwen3-1.7B vẫn thắng 7/7 sau khi sửa.
- **Quy tắc:** Mọi phép chọn (variant, hyper-param, seed) phải nêu rõ tập dùng để chọn ≠ tập báo cáo; ghi vào bảng.
- Xem thêm: HMMREF-Q1

### QL-A33 — Gộp các seed dùng chung cửa sổ eval
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A33 · 09/12/2026 (audit)
- **Chuyện gì xảy ra:** DerSimonian–Laird giả định ước lượng từng seed độc lập; các seed dùng lại cùng cửa sổ eval (ρ tới 0.9) → p-value quá lạc quan. Phân tích lại có tính tương quan vẫn giữ mọi kết luận C1/C2 (`analysis/V11_AUDIT.md`).
- **Quy tắc:** Protocol sau: bootstrap cửa sổ eval đồng thời qua các seed; không gộp như độc lập khi dữ liệu eval dùng chung.

### QL-A34 — V12 khoá một ô không khả thi (W2g128 cho tier {2,3,4})
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A34 · 09/12/2026
- **Chuyện gì xảy ra:** Ở W2g128, ngân sách uniform thấp hơn chi phí tối thiểu của tier {2,3,4} (mọi hàng 2 bit + tier id/perm mỗi hàng + overhead g_idx) → `skip tier_row_fisher_234: infeasible budget` trên Llama-3-8B. Chỉ tập fallback có tier 0-bit (`tier_row_fisher`) khả thi (V10/V11 đã cho thấy).
- **Quy tắc:** Trước khi khoá protocol, kiểm khả thi ngân sách của biến thể chính cho mọi ô (`lagrangian_alloc` min cost vs `bpw_uniform`); đây là phép tính CPU thuần từ shape.

### QL-C1 — Xấp xỉ Fisher đường chéo + hàng độc lập không dự đoán được ΔNLL ở bit thấp
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` C.1 · 07/12/2026
- **Chuyện gì xảy ra:** `tier_row_fisher` (PPL 163.5) kém GPTQ đồng đều (54.8) trên smoke.
- **Nguyên nhân:** Dùng proxy để phân bổ bit mà chưa kiểm định proxy.
- **Quy tắc:** Trước khi dùng một proxy để phân bổ phải kiểm định proxy: so ΔNLL dự đoán với ΔNLL đo được. `kappa.pt` lưu cả `dl_pred` (đo / dự đoán) cho mọi ma trận.

### QL-C4 — Baseline phải đáng tin trước khi so: act_order là thủ phạm làm GPTQ kém RTN trên SmolLM2
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` C.4
- **Chuyện gì xảy ra:** SmolLM2-1.7B W3g128: GPTQ (wt2 22.67) kém RTN (18.67), còn W4g128 GPTQ tốt hơn (9.14 vs 9.46). 3 job chẩn đoán `diag-gptq-*`: fp32 cho 23.05 (≈ fp16 22.67, số học fp16 không phải nguyên nhân); damp 0.1 cho 25.17 (không cứu được); tắt act_order cho 12.07. Kết luận: act_order (nhóm động theo thứ tự hoán vị) là thủ phạm. Mọi ô WQ thêm baseline GPTQ-noact, Δ tính so với GPTQ tốt nhất; lợi thế của tier ở W3g128 giảm từ −0.67 xuống −0.040 nats.
- **Nguyên nhân:** So với một thiết lập baseline mặc định duy nhất.
- **Quy tắc:** Luôn so với baseline mạnh nhất trong các thiết lập chuẩn; chẩn đoán baseline bất thường trước khi diễn giải.

## Kế thừa từ HMM-Develop — vận hành (3 mục)

### HMM-GAP-14 — (HMM→qlab) Analyze chấm trên tập dở dang, thiếu known-answer test và `--check` sau gộp
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 14 (L76, L75, L87, L92)
- **Chuyện gì xảy ra:** Rủi ro kết luận giả như HMM A62/A63 khi chấm trên tập chưa đủ hoặc scorer sai.
- **Quy tắc:** `analyze.py` thêm `--require-complete`, known-answer test, `--check`, không ghi đè báo cáo khi thiếu dữ liệu. Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu.

### HMM-OPS-76 — (HMM) H37 "đạt" giả trên 148/153 ô vì chấm trên tập dở dang
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L76; ISSUES A62, A63; PDF2 §6.1–6.3
- **Chuyện gì xảy ra:** H37 được kết luận "đạt" khi mới có 148/153 ô.
- **Quy tắc:** Viết quy tắc quyết định thành code trước khi có kết quả; không chấm trên tập dở dang. qlab: GAP — `analyze.py --require-complete`: mọi id trong plan DONE trong `state.json`, nếu không thoát 2; bảng kết luận chỉ sinh với cờ này.

### HMM-OPS-100 — (HMM) Agent phụ nhìn tập test, vi phạm PROTOCOL
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L100; ISSUES A69
- **Chuyện gì xảy ra:** Agent phụ không tuân PROTOCOL (A69).
- **Quy tắc:** Chỉ đưa agent phụ dữ liệu được phép xem. qlab: GAP (quy trình) — brief nêu rõ không đọc PPL test hay tập đánh giá cuối khi chọn cấu hình; chỉ dùng calib/dev.

## Kế thừa từ HMM-Develop — phương pháp (19 mục)

### HMM-M-1B-1 — Chọn siêu tham số/biến thể trên test thay vì calibration (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L07
- **Chuyện gì xảy ra:** HMM ghi A32 là sai phạm (thay đổi có tham chiếu test); OURS sau đó chọn theo NLL calibration + fallback. Ở Quant, `experiments/qlab/analyze.py` dòng 65–69 chọn `best_gptq` theo PPL wt2 test (bảo thủ cho tier, chấp nhận nếu ghi rõ) nhưng dòng 124–127 chọn "best tier variant" bằng `min(ppl_wikitext2)` trên test.
- **Nguyên nhân:** Lựa chọn dùng chính tập đánh giá → thiên vị cho phương pháp.
- **Quy tắc:** Mọi lựa chọn chỉ dùng calibration: chọn biến thể tier theo NLL calib-holdout (vd 32 chuỗi C4 train không dùng để quantize) hoặc cố định primary variant trong protocol; đổi tên bảng thành "oracle-over-variants (†, chẩn đoán)". Xem thêm: HMM-MGAP-1.

### HMM-M-1B-2 — Đọc kết quả từng phần khi wave chưa xong (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.B L08
- **Chuyện gì xảy ra:** HMM A63: H37 vượt ngưỡng trên 148/153 ô nhưng không qua trên đủ ô. Ở Quant, `RESULTS_V10.md` được sinh lại trong lúc wave chạy → dễ đọc kết quả từng phần và chỉnh kế hoạch.
- **Quy tắc:** Test đánh giá một lần cho mỗi (method, config); chỉ chạy `analyze.py` để quyết định khi wave đủ ô; xem giữa chừng chỉ kiểm sức khoẻ (NaN, PPL>1e3) và ghi log.

### HMM-M-1C-4 — Đếm W/T/L theo ngưỡng điểm thay vì CI làm sai kết luận (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L16 (`research/reports/E37_OFFLINE_RECOUNT.md`)
- **Chuyện gì xảy ra:** Đếm theo ±0.005 điểm cho 49/26/16, đếm lại theo CI cho 37/45/9 — kết luận thay đổi. Quant: MỘT PHẦN (có CI bootstrap trong analyze.py, chưa đếm W/T/L).
- **Quy tắc:** Phân loại thắng/hoà/thua theo CI hai phía: thắng khi CI hoàn toàn < 0 (ΔNLL), thua khi hoàn toàn > 0, còn lại hoà; không dùng ngưỡng điểm ±δ để đếm.

### HMM-M-1C-6 — Kết quả quá tốt do baseline yếu (C4) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.C L18
- **Chuyện gì xảy ra:** Quant gặp đúng trường hợp C4: lợi thế tier W3g128 −0.67 nats co còn −0.040 sau khi chữa GPTQ act_order. HMM có self-trigger "too good ⇒ audit leakage", F24 published-number audit. Quant: CÓ (thực tế), THIẾU (quy tắc viết).
- **Nguyên nhân:** Baseline GPTQ cấu hình sai/yếu.
- **Quy tắc:** ΔNLL < −0.1 nats ⇒ bắt buộc chạy diag baseline (act_order on/off, damp, fp32, desc_act, true-sequential) trước khi ghi finding.

### HMM-M-1E-1 — Baseline bị lưới tham số hẹp hơn phương pháp (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L30 (A21–A26, A25, A46, D31, R11)
- **Chuyện gì xảy ra:** HMM lỗi A21–A26 (lưới hẹp, sai đơn vị) — bài học đắt nhất cùng A33, A34. Quant chỉ làm diag-gptq sau sự cố C4. Quant: MỘT PHẦN.
- **Quy tắc:** Baseline hưởng lưới data-driven như phương pháp: GPTQ act_order × damp {0.001, 0.01, 0.1} × true_sequential × static_groups (+ AWQ nếu có), chọn theo calib-holdout; chọn rơi vào biên damp → mở rộng lưới một lần.

### HMM-M-1E-2 — So sánh run khác phần cứng/dtype (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L31 (A84, A48)
- **Chuyện gì xảy ra:** HMM A84 so sánh run trên phần cứng khác nhau; dung sai cross-platform đo được 1e-6 rel (A48). Quant: CÓ một phần (q4b-rtx ép fp16), thiếu cột provenance.
- **Quy tắc:** Chỉ so tier vs GPTQ trong cùng ô, cùng khối test, cùng GPU/dtype; bảng có cột GPU/dtype; không trộn run T4 và RTX trong một Δ.

### HMM-M-1E-3 — Không tái lập được số công bố của baseline (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.E L32 (F24, A33, A34)
- **Chuyện gì xảy ra:** HMM F24: baseline thấp hơn công bố ~4–7 điểm → tìm ra A33 (độ phân giải input sai); A34 tách causal vs offline. Quant: MỘT PHẦN (docs/04 yêu cầu, chưa có bảng).
- **Quy tắc:** Lập bảng GPTQ/AWQ PPL Qwen3 W4g128 của mình vs số công bố (GPTQ paper, AutoGPTQ, llm-compressor), phải trong 0.1 PPL; lệch thì tìm nguyên nhân trước khi so.

### HMM-M-1I-6 — Chạy lớn khi tiền đề của phương pháp không có (CCBF) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.I L68, §0 mục 12 (`HANDOFF_CCBF.md` §5)
- **Chuyện gì xảy ra:** Trong CCBF, τ theo điều kiện gần như bằng nhau → CCBF ≈ fixed; phải pivot trung thực ("one experiment decides whether it lives").
- **Nguyên nhân:** Không đo trước độ dị biệt mà phương pháp khai thác.
- **Quy tắc:** Đo phân tán Fisher theo hàng/layer cho mỗi model trước khi chạy lớn; hệ số biến thiên nhỏ ở model X → viết trước dự đoán tier ≈ GPTQ ở X. Xem thêm: HMM-M-1D-3.

### HMM-M-1J-3 — Chọn siêu tham số lồng hai lần trên cùng dữ liệu (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.J L72 (§B0.2 `grids.py` → `protocol_lock.json`; A41)
- **Chuyện gì xảy ra:** HMM A41: siêu tham số lồng được chọn ở bước hai trên cùng dữ liệu đã dùng chọn bước một. Quant: MỘT PHẦN (lưới tập trung trong `make_plan.py`, chưa băm/khoá).
- **Quy tắc:** Khai báo lưới một chỗ (`TIER_VARIANTS`, `TARGETS`, lưới GPTQ trong `make_plan.py`), băm vào protocol lock; không chọn kcal/damp lần hai trên cùng tập đã chọn variant.

### HMM-MGAP-1 — Quant chọn "best tier variant" trên test (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 1 — mức *Chặn*
- **Chuyện gì xảy ra:** `analyze.py` dòng 124–127 chọn biến thể tier trên test → thiên vị cho phương pháp.
- **Quy tắc:** Cố định primary variant trong protocol hoặc chọn trên calib-holdout; đánh † bảng hiện tại; lưu calib_matrix và chặn truy cập test bằng code. Xem thêm: HMM-M-1B-1, HMM-M-1J-1, HMM-M-1J-2.

### HMM-MGAP-2 — Quant chỉ có 1 seed calibration (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 2 — mức *Chặn*
- **Chuyện gì xảy ra:** `jobs.py` dùng `set_seed(0)`, calib seed=0, trong khi docs/04 yêu cầu ≥3/≥5 seed.
- **Quy tắc:** Chạy 3 seed cho ô chính (W3g128, W2g128, W4g128 × 2 model). Xem thêm: HMM-M-1D-6.

### HMM-MGAP-3 — Chưa có giao thức khoá và tập xác nhận chưa nhìn (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 3 — mức *Chặn*
- **Chuyện gì xảy ra:** Toàn bộ ô V10 đã nhìn → chỉ là dev, không có bằng chứng xác nhận.
- **Quy tắc:** Khoá PROTOCOL rồi chạy confirmation trên model/dataset mới. Xem thêm: HMM-M-1A-1, HMM-M-1A-3, HMM-M-1B-3.

### HMM-MGAP-4 — Baseline chưa đủ mạnh và chưa tái lập số công bố (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 4 — mức *Nặng*
- **Chuyện gì xảy ra:** Thiếu bảng tái lập số công bố GPTQ/AWQ, lưới GPTQ chưa chọn theo calib, chưa có baseline mixed-precision cạnh tranh.
- **Quy tắc:** Lập bảng tái lập, chọn lưới GPTQ theo calib, thêm ≥1 baseline mixed-precision (SliM-LLM/OWQ/HAWQ-style) cùng bpw thực. Xem thêm: HMM-M-1E-1 … HMM-M-1E-6.

### HMM-MGAP-5 — Thiếu thống kê cấp paper (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 5 — mức *Nặng*
- **Chuyện gì xảy ra:** Chưa có Holm theo họ, DL gộp qua model, W/T/L theo CI, cluster bootstrap theo bài/tài liệu.
- **Quy tắc:** Bổ sung đủ bốn thứ trên theo công thức §3. Xem thêm: HMM-M-1C-3, HMM-M-1C-4, HMM-M-1D-1, HMM-M-1D-2, HMM-M-1D-9.

### HMM-MGAP-6 — Thiếu control và đo headroom (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 6 — mức *Nặng*
- **Chuyện gì xảy ra:** Chưa có random-tier, shuffled-Fisher, oracle allocation, premise check (phân tán Fisher), synthetic exact-oracle.
- **Quy tắc:** Chạy các control/headroom này trước khi tối ưu tiếp biến thể tier. Xem thêm: HMM-M-1A-4, HMM-M-1D-3, HMM-M-1D-4, HMM-M-1I-6.

### HMM-MGAP-9 — Biến thể thêm sau chưa gắn nhãn post-hoc (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 9 — mức *Vừa*
- **Chuyện gì xảy ra:** kcal, sdc, gptqnoact, -rtx được thêm sau khi thấy kết quả nhưng không đánh † và không có decision log.
- **Quy tắc:** Đánh † cho các biến thể này và ghi decision log kèm "thêm sau khi thấy kết quả: có/không". Xem thêm: HMM-M-1C-3, HMM-M-1H-2.

### HMM-MGAP-10 — Chưa có quy tắc collapsed regime cho W2, normalised gain, regime map (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 10 — mức *Vừa*
- **Chuyện gì xảy ra:** Ô W2 sụp làm ΔNLL trung bình bị chi phối; chưa có chỉ số tương đối và bản đồ chế độ.
- **Quy tắc:** Khai báo collapsed regime rule, báo normalised gain, trình bày regime map. Xem thêm: HMM-M-1B-5, HMM-M-1D-8, HMM-M-1F-4.

### HMM-MGAP-11 — Novelty matrix thiếu mức xác minh; chưa có bảng reviewer (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 11 — mức *Vừa*
- **Chuyện gì xảy ra:** docs/01_survey, 01b chưa có mức xác minh, verdict và "claims cần tránh"; chưa có bảng R1..Rn.
- **Quy tắc:** Bổ sung novelty matrix có mức xác minh + claims cần tránh, và bảng reviewer R1..Rn. Xem thêm: HMM-M-1I-2, HMM-M-1I-3.

### HMM-MGAP-12 — Chưa có ablation ladder, bảng "thành phần trả tiền", failure analysis (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §4 gap 12 — mức *Vừa*
- **Chuyện gì xảy ra:** Có nhiều biến thể nhưng chưa xếp thành ladder, chưa chứng minh từng thành phần đóng góp, chưa phân tích lỗi khi tier thua.
- **Quy tắc:** Dựng ladder từ kết quả đã lưu, bảng thành phần, failure analysis theo template §2.6. Xem thêm: HMM-M-1F-1, HMM-M-1F-3, HMM-M-1I-7.

### NEW-20261213-R1 — Chọn siêu tham số với solver A rồi dùng với solver B (CDQ E05 → E08)
- **Nguồn:** `tracks/cdq/state/audit_E08.md`, `HANDOFF_STATUS.md` §8.3 · 13/12/2026.
- **Chuyện gì xảy ra:** λD=10 chọn trên dev với code solver (E05-v2), solver chọn ở E07 là scale; E08 dùng scale+λD=10 và so với scale λD=0 → ΔDNR ≈ 0. E07 cho thấy riêng sức chứa solver ở λD=0 đã giảm DNR .90 → .19 (both .14): lợi ích "phương pháp" ở dev thực chất là lợi ích solver.
- **Quy tắc:** chọn siêu tham số của mục tiêu bằng CHÍNH solver dùng ở test; luôn có arm "cùng solver, không có thành phần mới" ngay từ dev; báo riêng phần lợi ích do solver và do mục tiêu.

### NEW-20261213-R2 — Bỏ sót baseline "rẻ" mạnh: static range calibration thắng AKV (K05_Q)
- **Nguồn:** `tracks/akv/state/audit_K05_Q.md` · 12/12/2026.
- **Chuyện gì xảy ra:** AKV thắng RTN +12.4% nhưng static per-(layer, head) calibration (0 chi phí runtime) thắng AKV 14.8%; phát hiện ở node thứ 5 sau ~1 ngày GPU.
- **Quy tắc:** đưa baseline rẻ/hiển nhiên mạnh nhất (calibration lưới, clipping) vào node đo ĐẦU TIÊN có LLM; một phương pháp chỉnh mã phải được đo TRÊN lưới đã hiệu chỉnh.

### NEW-20261213-R3 — Solver rời rạc không điều chuẩn overfit probe hạng thấp (AKV K04_Q v1)
- **Nguồn:** `tracks/akv/state/audit_K04_Q.md` · 12/12/2026.
- **Chuyện gì xảy ra:** probe erank ~3/32, cond 576–7284; solver chấp nhận move dọc hướng gần-null → lỗi probe giảm, lỗi held-out ×3; kết quả −15…−54% so với RTN.
- **Quy tắc:** báo erank/cond của ma trận probe trước khi tối ưu; điều chuẩn (λ) là mặc định, không phải rescue; đánh giá trên token held-out.

### NEW-20261213-R4 — Baseline tái hiện có thể hỏng: GPTQ-init W3 Llama-3.2-3B PPL 376 (CDQ E09_L)
- **Nguồn:** `tracks/cdq/state/evidence/E09_L.json` · 13/12/2026.
- **Quy tắc:** mọi baseline tự cài (GPTQ/AWQ/RTN) phải đối chiếu PPL với thư viện chuẩn trên cùng mô hình trước khi dùng làm init hoặc làm điểm so sánh; một "cải thiện" lớn so với baseline bất thường là tín hiệu kiểm baseline trước.

### NEW-20261213-R5 — Hiệu ứng có ý nghĩa thống kê nhưng nhỏ hơn ngưỡng ở cả 2 họ (REQ H1 ≈ 3% < 5%)
- **Nguồn:** `tracks/req/REPORT_NEGATIVE.md` · 12/12/2026.
- **Chuyện gì xảy ra:** mọi kiểm tra H1 (CI > 0, mọi seed > 0, ≥ 4/6 layer) đạt, chỉ cỡ hiệu ứng trượt; phần lớn gain là sửa route drift mà replay route FP đã làm tốt hơn.
- **Quy tắc:** pilot "oracle headroom" phải so với oracle của baseline đơn giản hơn (replay route FP, tái tối ưu trọng số) ngay trong cùng node; kill sớm khi headroom < ngưỡng thay vì xây tiếp pipeline.

### NEW-20261213-R6 — Báo con số tiêu đề ở cỡ mẫu lớn nhất, che việc phương pháp hỏng ở cỡ mẫu nhỏ/khi dịch phân phối (CCIPQ C-G2)
- **Nguồn:** báo cáo nhánh C nêu rank ρ 0.939 (n=2048); evidence cho thấy median ρ 0.34 ở n128, 0.80 ở n512, 0.63 khi dịch nguồn; false-safe 0.163 ở n128.
- **Quy tắc:** mọi chỉ số ước lượng phải báo theo cả dải cỡ mẫu và điều kiện dịch phân phối đã prereg; khoảng tin cậy phải gồm cả sai lệch hệ thống (bias), không chỉ phương sai lấy mẫu — kiểm `bias / half-width` trước khi tin coverage.

### NEW-20261213-R7 — Thành phần "mới" duy nhất sau khi lọc prior-art lại là thành phần làm hại (FQGQ B-G2)
- **Nguồn:** sau audit B0-01 chỉ còn "kiểm soát độ cong trong chọn mã nguyên"; ở B1-01 bản bỏ độ cong thắng bản đầy đủ 8/14 ô, control Kronecker kiểu YAQA (prior art) mạnh nhất 13/14 ô, LCB>0 ở 0/14.
- **Quy tắc:** khi novelty audit thu hẹp claim về một thành phần, gate synthetic sớm nhất phải có ablation "bỏ đúng thành phần đó" và control prior-art mạnh nhất cùng solver; nếu ablation thắng → dừng ngay, không tốn GPU. (Áp dụng tốt ở V0.4: B dừng với 0 GPU-h.)
