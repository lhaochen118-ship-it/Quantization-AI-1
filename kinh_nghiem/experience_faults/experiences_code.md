# Lỗi đã mắc — Code, test, số học

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 29 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (21 mục)

### HMMREF-L5 — Vòng lặp Python O(T²M) và SeqSLAM chưa vector hoá
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 5 · 27/11/2026
- **Chuyện gì xảy ra:** Biểu thức `p[has]` nằm trong vòng lặp làm độ phức tạp thành O(T²M); SeqSLAM viết bằng vòng lặp chạy chậm.
- **Nguyên nhân:** Indexing boolean lặp lại trong vòng lặp thời gian, không vector hoá.
- **Quy tắc:** Vector hoá các baseline như SeqSLAM và giữ test so khớp với vòng lặp tham chiếu. Không để fancy-indexing trong vòng lặp nóng.

### HMMREF-R2 — Sai quy ước toạ độ / kích thước ảnh đầu vào (A27/A28 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R2 · 28/11/2026
- **Chuyện gì xảy ra:** Kernel GPU chạy với quy ước toạ độ và kích thước ảnh đầu vào sai.
- **Quy tắc:** Kernel GPU luôn có self-check (Sampson px, kích thước ảnh = mặc định repo gốc) in ra log trước khi chạy dài.

### HMMREF-R3 — OpenCV ném lỗi trên cặp suy biến làm chết cả chunk (A29 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R3 · 28/11/2026
- **Chuyện gì xảy ra:** Một cặp ảnh suy biến khiến OpenCV raise, cả chunk xử lý chết theo.
- **Quy tắc:** Mọi lời gọi RANSAC/PnP bọc try/except, lỗi thì trả 0 inlier. Unit bị lỗi được trả lại hàng đợi (runner L4x4).

### HMMREF-R19 — Kích thước giải mã phụ thuộc cách chia unit
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R19 · 29/11/2026
- **Chuyện gì xảy ra:** Kích thước giải mã tính theo ảnh đầu của từng unit, nên kết quả có thể phụ thuộc cách chia unit khi part có ảnh khác cỡ. Phát hiện khi rà code, chưa ảnh hưởng run nào (đường ống chưa chạy GPU).
- **Quy tắc:** Một kích thước cho mỗi part; có test `x_mixed` (unit 16 so với 5) để kết quả không đổi theo cách chia.

### QL-A1 — `@torch.no_grad()` bị tách khỏi `eval_nll_positions` khi chèn hàm bằng thay chuỗi
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A1 · 07/12/2026
- **Chuyện gì xảy ra:** Chèn hàm mới `token_nll` bằng thay chuỗi tại mốc `"\ndef eval_nll_positions("`; decorator nằm trước mốc nên rơi sang hàm mới. Autograd giữ toàn bộ đồ thị, gây OOM ở 4 job KV (mất ~4 lượt push và ~20 phút).
- **Nguyên nhân:** Sửa code bằng thao tác chuỗi không nhìn dòng phía trên `def`.
- **Quy tắc:** Không chèn code ngay trước `def` mà không xem dòng phía trên. Sau mỗi sửa bằng script: `ast.parse`, chạy test và đọc lại vùng vừa sửa. Đã thêm test `test_numerics_fp16_and_chunking` gọi trực tiếp `eval_nll_positions`.

### QL-A3 — κ theo từng tier không co (`tier_*_calib`) cắt bỏ cả ma trận
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A3 · 07/12/2026
- **Chuyện gì xảy ra:** Smoke: 39 ma trận bị cắt, PPL 6.7 triệu. 8 job wq đã chạy với code này trước khi phát hiện. Đã thêm `tier_*_kcal` (κ gộp theo ma trận, kẹp trong [¼, 4] × trung vị cùng loại ma trận), 8 job bổ sung `-kcal`, giữ `_calib` làm ablation.
- **Nguyên nhân:** ΔNLL đo ở RTN-4 bit thường ≤ 0 do nhiễu nên κ = 0, khiến tier 0 (bỏ hàng) "miễn phí" với bộ phân bổ.
- **Quy tắc:** Mọi hệ số hiệu chỉnh nhân phải có sàn/co (shrinkage). Trước khi chạy thật phải xem histogram phân bổ (tỉ lệ tier 0). Không đẩy biến thể mà smoke chưa chạy xong.
- Xem thêm: QL-C2

### QL-A4 — Lỗi thụt dòng khi bọc try/except bằng script
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A4 · 07/12/2026
- **Chuyện gì xảy ra:** Thao tác chuỗi thêm thụt dòng không đều; bắt được bằng `ast.parse` trước khi push. Viết lại bằng hàm lồng `measure_kappa()` có `finally` khôi phục trọng số.
- **Quy tắc:** Sửa khối lớn thì viết lại cả khối, không vá thụt dòng bằng thao tác chuỗi.

### QL-A5 — `build_jobs` dùng định dạng `%` va với `%Y` của strftime
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A5 · 07/12/2026
- **Chuyện gì xảy ra:** Template mã nguồn bằng `%` gây `ValueError` khi build. Sửa bằng `.replace("__PINS__", …)`.
- **Quy tắc:** Template mã nguồn chỉ dùng placeholder và `.replace`.

### QL-A6 — `capture_layer0_inputs` ép `.view(1,-1)` làm hỏng batch 2D (CNRG)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A6 · 07/12/2026
- **Chuyện gì xảy ra:** Hàm dùng chung chỉ được test với 1 dạng input; bắt được ở smoke. Sửa: `s.view(1,-1) if s.dim()==1 else s`.
- **Quy tắc:** Test hàm dùng chung với mọi shape mà các caller dùng.

### QL-A7 — Kiểm tra cắt cụt chỉ dùng `eos_token_id`
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A7 · 07/12/2026
- **Chuyện gì xảy ra:** Chat template Qwen kết thúc lượt bằng `<|im_end|>` nên tỉ lệ cắt cụt bị sai. Sửa: `eos_ids(tok)` gom mọi token kết thúc.
- **Quy tắc:** Lấy token kết thúc từ chat template, không chỉ từ `eos_token_id`.

### QL-A8 — Gọi API `is_bf16_supported(including_emulation=…)` không có ở mọi bản torch
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A8 · 07/12/2026
- **Chuyện gì xảy ra:** Dùng API mới chưa kiểm, có thể crash trên image cũ. Sửa: `get_device_capability()[0] >= 8`.
- **Quy tắc:** Chỉ dùng API ổn định; kiểm phiên bản torch trên image Kaggle (2.11 + cu130).

### QL-A9 — Hardcode `"cuda"`
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A9 · 07/12/2026
- **Chuyện gì xảy ra:** Không chạy smoke được trên CPU. Sửa: `DEV` tự chọn; truy vấn bộ nhớ có kiểm `cuda.is_available()`.
- **Quy tắc:** Không hardcode thiết bị.

### QL-A13 — `build_jobs` nhúng `CFG = json.dumps(cfg)` vào mã Python
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A13 · 07/12/2026
- **Chuyện gì xảy ra:** JSON `false`/`true`/`null` không phải cú pháp Python; job `diag-gptq-*-noact` (`act_order: false`) lỗi `NameError` sau 3 phút. Sửa: `CFG = json.loads(<chuỗi JSON>)`; `release.py` thêm plan gate: build script cho mọi job trong `plan.json`, `ast.parse`, và CFG đánh giá ra phải đúng bằng cfg.
- **Nguyên nhân:** Test chỉ chạy qlab/jobs, không chạy script đã build.
- **Quy tắc:** Test phải bao cả artefact thật được đẩy lên (script đã build), không chỉ thư viện.

### QL-A22 — Fisher fp16 tràn số khi đổi sang RTX 96 GB: 7/7 job RTX chết ở phút 25
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A22
- **Chuyện gì xảy ra:** `output_fisher` chọn ctx theo VRAM (`gmem > 40` → 2048, T4 → 512) với loss-scale tĩnh 256 cho fp16. Trên RTX, ctx=2048 + scale 256 → gradient fp16 inf → "non-finite Fisher in 50 matrices"; mất ~25 phút × 7 job RTX.
- **Nguyên nhân:** Test chỉ phủ T4-shape (ctx 512). Sửa: backoff kiểu AMP, kiểm finite sau MỖI sample (fail fast), non-finite → restart toàn bộ ở scale/16 … tới 1, rồi ctx/4 với scale gốc; không trộn lần thử; ghi `fisher_retries` vào PROV. Test bơm inf qua o_proj (downstream; tensor hook trên chính output q_proj chạy SAU full_backward_hook nên không bắt được) cho cả 2 nhánh.
- **Quy tắc:** Mọi tham số tự chọn theo phần cứng (ctx, batch, loss scale, chunk) phải có test cho TỪNG nhánh phần cứng; tràn/NaN phải tự phục hồi được, không chỉ raise ở cuối. Retry cùng config sau lỗi xác định là phí GPU: đọc log trước khi để orchestrator retry. Smoke/unit test của orchestrator chạy trong thư mục scratch (nó tạo `w/`, `w2/`, `accs.txt`), không chạy trong repo.

### QL-A26 — GPTQ Cholesky fail (H không PD) trên T4 fp16 với calib onpolicy (Qwen3-4B), orchestrator retry y nguyên
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A26
- **Chuyện gì xảy ra:** `forq-q4-w3` (T4, fp16) worker 1 chết ở 7050 s: `linalg.cholesky ... leading minor of order 2 is not positive-definite` ở run onpolicy. Orchestrator coi là ERROR, retry trên T4 (thêm ~8 h chắc chắn lỗi lại). Đã huỷ tay, chuyển job sang RTX (bf16) và chạy lại cả 5 calib trong 1 job (cùng dtype; không trộn kết quả T4 fp16 dở dang).
- **Nguyên nhân:** fp16 trên T4 cho model ≥ 4B là nguồn tràn số lặp lại (A22 Fisher, A26 Hessian). Sửa code: `gptq_quantize` kiểm H finite → `FloatingPointError` rõ ràng; H hữu hạn nhưng không PD → tăng damping ×10 tối đa 3 lần (AutoGPTQ), ghi `gptq_damp_escalations` vào PROV; lần thử đầu bit-identical với code cũ.
- **Quy tắc:** ERROR có Python traceback = lỗi CODE, không tự retry với cùng release; chỉ retry khi release sha đổi hoặc lỗi hạ tầng (SIGKILL/NO_GPU/quota). Job ≥ 4B ưu tiên RTX/L4 (bf16).
- Xem thêm: QL-A27, QL-A20

### QL-A36 — Lambda forward-hook trả giá trị âm thầm thay output của module
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A36 · 09/12/2026 (code V13)
- **Chuyện gì xảy ra:** `register_forward_hook(lambda m, i, o: buf.copy_(i[0]))` trả tensor từ `copy_`, PyTorch lấy giá trị khác None làm output mới. Trong bản port AWQ, output của `gate_proj` bị thay bằng input (chỉ lộ ra thành lỗi shape khi so với llm-awq); trong driver SliM một lambda trả tuple đã có thể thay output q/gate.
- **Quy tắc:** Hook chỉ ghi nhận phải là hàm có tên, không return (hoặc kết thúc bằng `None`). Mọi phương pháp mới phải so số với bản cài tham chiếu trước khi release.

### QL-A37 — Repo tham chiếu không chạy đúng trên transformers hiện tại
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A37 · 09/12/2026 (code V13)
- **Chuyện gì xảy ra:** llm-awq `run_awq` làm `layer(inps)[0]`; decoder layer trong transformers ≥ 4.48 trả tensor, nên `[0]` lấy hàng batch đầu và âm thầm làm hỏng input từ layer ≥ 2 (lộ ra thành lỗi shape).
- **Quy tắc:** Khi dùng repo tham chiếu làm ground truth, chỉ vá đúng phần lệch API (có ghi chú) và kiểm bằng nhau trên ≥ 2 layer.

### QL-A41 — Bug sửa ở một script nhưng không sửa ở script anh em; probe mất stage cuối
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A41 · 09/12/2026 (probe Phase-0 V14)
- **Chuyện gì xảy ra:** `nll_*.pt` lưu list Python, không phải tensor. Bug đã sửa trong `theory_v14.py` một giờ trước probe nhưng `probe_body.py` vẫn `v.double()`. Probe crash sau stage concurrency, phép đo tốc độ nạp trọng số RTX (stage 4) không chạy; tốn ~5 phút RTX.
- **Quy tắc:** Khi tìm thấy bug định dạng dữ liệu, grep mọi script đọc định dạng đó (`grep -rn "nll_" scratch/ qlab/ analysis/`) và sửa hết. Chạy probe mới đầu-cuối trên CPU với file đã lưu trước khi push. Đặt stage rẻ, độc lập lên đầu hoặc trong try-block riêng để một lỗi không làm mất các stage khác.

### QL-B1 — Bộ điều phối đọc thẳng `jobs.py` đang sửa mỗi lần push
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B1 · 07/12/2026
- **Chuyện gì xảy ra:** Code chưa test (A1) lên Kaggle ngay.
- **Quy tắc:** `release.py` chạy toàn bộ test rồi mới đóng băng bản sao vào `qlab/release/` (`RELEASE_OK` + sha256); `build_jobs` từ chối build nếu không có release. Quy trình: sửa → `python3 release.py` → xong mới restart bộ điều phối.

### QL-B4 — Sửa cấu hình bằng `sed` không khớp
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B4 · 07/12/2026
- **Chuyện gì xảy ra:** `MAX_GPU_PER_ACC` thật ra đọc từ biến môi trường nên `sed` không có tác dụng; chạy với 1 phiên/tài khoản thay vì 2.
- **Quy tắc:** Sau mỗi sửa cấu hình: grep lại và đọc kết quả. Không bỏ qua output báo không khớp.

### NEW-20261210-4 — Di chuyển tài liệu do script sinh ra phải sửa cả đường dẫn ghi của script
- **Nguồn:** sắp xếp repo, 10/12/2026 (`experiments/qlab/analyze*.py`)
- **Chuyện gì xảy ra:** `RESULTS_V1x.md` do `analyze*.py` ghi vào `HERE/..`. Khi chuyển các file này sang `experiments/qlab_docs/`, nếu không sửa `OUTMD`, lần chạy sau sẽ sinh file ở chỗ cũ và tạo ra hai bản lệch nhau. `analyze.py` còn ghi `results_tables.json` vào `dirname(OUTMD)`, nên khi đổi `OUTMD` file json cũng bị chuyển theo.
- **Quy tắc:** Trước khi `git mv` một file, `grep` tên file đó trong code (cả đường dẫn ghép bằng `os.path.join`). Sửa đường dẫn ghi và kiểm tra các file phụ được ghi "cạnh" nó.

## Kế thừa từ HMM-Develop — vận hành (4 mục)

### HMM-OPS-68 — (HMM) Script trên Kaggle nuốt lỗi: 8 ô hỏng âm thầm
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L68; ISSUES A59
- **Chuyện gì xảy ra:** 8 ô hỏng mà job vẫn rc 0.
- **Quy tắc:** Tạo thư mục output; lỗi thì `exit 1`; không nuốt lỗi với rc 0. qlab: MỘT PHẦN (`jobs.py:298` bắt mọi exception `skip <name>` rồi vẫn `] DONE`) — `finish()` in `QLAB_SKIPPED n=<k>`, orchestrator coi `n>0` là `PARTIAL`, báo trong `analyze.py`.

### HMM-OPS-70 — (HMM) Gói code gửi đi thiếu module được import
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L70; ISSUES A74b
- **Chuyện gì xảy ra:** `ModuleNotFoundError: research.pilots` trên Kaggle.
- **Quy tắc:** Gói gửi đi phải chứa mọi module được import; chạy thử script đã build. qlab: ĐÃ CÓ (script một file; A13 chạy thử script đã build).

### HMM-OPS-73 — (HMM) So float bằng `==` giữa các máy; tính lại theo khúc lệch bit
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L73; ISSUES A68, A72
- **Chuyện gì xảy ra:** `np.logspace` lệch 1 ulp trên CPU AMD; tích float32 lệch bit theo hình dạng ma trận.
- **Quy tắc:** So float giữa máy dùng dung sai; tính một lần rồi cắt thay vì tính lại theo khúc. qlab: ĐÃ CÓ một phần — rà các assert `==` trên float trong self-check của `jobs.py`.

### HMM-OPS-79 — (HMM) Không ghim phiên bản / clone nông gây lỗi tái lập
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L79; ISSUES A40, A47
- **Chuyện gì xảy ra:** Sự cố do phiên bản không ghim và clone nông (A40, A47).
- **Quy tắc:** Ghim phiên bản; clone đầy đủ. qlab: ĐÃ CÓ (`PIN` trong `build_jobs.py`). Xem thêm: HMM-OPS-27.

## Kế thừa từ HMM-Develop — phương pháp (1 mục)

### HMM-M-1D-7 — Hàm thống kê chia 0 ở trường hợp biên (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.D L26 (A55/A56)
- **Chuyện gì xảy ra:** HMM A55/A56: chỉ có 1 nhóm → SE=0 → chia 0; sửa bằng sàn SE 1e-3. Quant: THIẾU test.
- **Quy tắc:** Viết unit test cho `boot`, `mcnemar`, DL, Holm với n=1, mọi Δ=0, cửa sổ NaN, ô thiếu; đặt sàn SE (~1e-4 nats cho ΔNLL).

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (3 mục)

### QL-A52 — Test mặc định trỏ vào đường dẫn scratchpad của phiên cũ, release thất bại sau khi phiên đổi
- **Nguồn:** V16, 2026-12-10 khoảng 19:30 UTC. `release.py` → `test_offload.py`: `OSError: Repo id must be in the form ...` với `/tmp/claude-0/s/157881563250/scratchpad/tokt/...`; scratchpad của phiên hiện tại có id khác.
- **Quy tắc:** test không được hard-code đường dẫn có id phiên. Phải dò bằng glob (`/tmp/claude-0/s/*/scratchpad/...`) hoặc nhận qua biến môi trường. Khi release thất bại, đọc dòng lỗi cuối trước khi nghĩ là lỗi code mới.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QL-A63 — Tag GPTQ không có hậu tố `_at_`: tách tag theo `_at_` bỏ sót baseline
- **Nguồn:** V17, `analyze_v17.py` bản đầu (11/12/2026). Tag `gptq_w3g128` không chứa `_at_`, file NLL là `nll_gptq_w3g128.pt`. Kết quả: parity E01 cho GPTQ và anchor GPTQ trong bộ chọn E03 bị bỏ qua lặng lẽ.
- **Quy tắc:** chuẩn hoá tag baseline (`gptq_w*g*` → `gptq`, loại `noact`) ở một hàm duy nhất. Sau mỗi lần chạy, kiểm tra bảng có đủ mọi phương pháp mong đợi (đếm dòng theo tag).
- _Có ở nhánh: 17._

### QL-A67 — Job T4 ×2 chia biến thể ra `w0/`, `w1/`: script phân tích chỉ đọc thư mục gốc nên bỏ sót cả job
- **Nguồn:** V17, `analyze_v17.py`, 11/12/2026 11:55 UTC. `v17-t-l32-*` (T4 ×2) có `results.jsonl`, `nll_*`, `alloc_*` nằm trong `w0/` và `w1/`; bảng E03 không có L32 mà không báo gì (cùng kiểu lỗi im lặng với QL-A66).
- **Quy tắc:** mọi hàm đọc kết quả phải tìm cả `w0/`, `w1/` (một hàm `_find` dùng chung). Sau phân tích, đếm số ô so với số job DONE.
- _Có ở nhánh: 17._
