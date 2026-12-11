# Lỗi đã mắc — GPU: tầng RTX/L4/T4, VRAM, dtype, kernel

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 24 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (13 mục)

### HMMREF-R16 — Đổi độ phân giải nhưng giữ batch → CUDA OOM trên T4 (A33 của HMM)
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R16 · 28/11/2026
- **Chuyện gì xảy ra:** Đổi độ phân giải 322² → 640×480 nhưng giữ batch 64 → CUDA OOM trên T4 ở 5/8 kernel.
- **Quy tắc:** Khi đổi kích thước ảnh, dò lại batch hoặc cho batch tỉ lệ nghịch với số pixel (hướng dẫn L4x4 §5.1); `build_a33` dùng batch ∝ 1/(h·w).

### HMMREF-R18 — "FP32" trên L4 thật ra là TF32
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` R18 · 29/11/2026
- **Chuyện gì xảy ra:** PyTorch mặc định bật TF32 cho conv trên Ampere/Ada, nên "FP32" trên L4 không phải FP32 thật (T4 thì là FP32 thật); kết quả giữa các GPU không cùng độ chính xác.
- **Quy tắc:** Đặt FP32 thật làm mặc định; chỉ dùng TF32/BF16 khi qua cổng kiểm cos ≥ 0.999 và NN không đổi (`task_extract._ensure_precision`).

### QL-A2 — OOM khi tính log-softmax full-vocab ở 8192 token
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A2 · 07/12/2026
- **Chuyện gì xảy ra:** Log-softmax full-vocab ở 8192 token ≈ 4.6 GB fp32; `kv-q17b-ctx8k` lỗi 2 lần. Sửa: `token_nll` / `eval_ppl` / `token_stats` tính theo đoạn 512–1024 token.
- **Nguyên nhân:** Giả định GPU lớn (RTX PRO 6000 96 GB), không tính bộ nhớ cho T4 16 GB.
- **Quy tắc:** Mọi phép tính `lm_head`/softmax trên vocab 150k luôn chia đoạn. Thiết kế bộ nhớ cho GPU nhỏ nhất có thể nhận (T4 16 GB, không có bf16).

### QL-A10 — Fisher OOM trên T4 với Qwen3-1.7B ở ctx 2048
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A10 · 07/12/2026
- **Chuyện gì xảy ra:** 3 job wq Qwen3-1.7B lỗi sau ~40 phút (pass 1 xong, chết ở Fisher).
- **Nguyên nhân:** `model(ids, labels=ids)` dựng logits [2048 × 151 936] fp16, CE upcast fp32 và giữ softmax để backward (~3 GB), cộng activation của 28 layer. Sửa: loss tự tính từ hidden states `model.model(...)`, CE theo đoạn 1024 vị trí, mỗi đoạn `checkpoint`; nếu vẫn OOM thì khởi động lại toàn bộ ước lượng ở ctx/4 (không trộn ctx), ghi `PROV["fisher_ctx"]`. Test khớp Fisher của HF-loss tới 1e-5, OOM giả lập thì về ctx 512.
- **Quy tắc:** Không bao giờ gọi `model(..., labels=...)` khi có backward trên vocab lớn. Mọi đường forward/backward phải có ước lượng bộ nhớ cho T4.

### QL-A11 — Qwen3-4B OOM ở pass 1 / GPTQ trên T4 do giữ 2 bản cache
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A11 · 07/12/2026
- **Chuyện gì xảy ra:** 1 job q4b lỗi; các job q4b đang xếp hàng phải xoá và đẩy lại.
- **Nguyên nhân:** Model 8 GB + 2 bản cache activation (128×2048×2560 fp16 = 1.3 GB mỗi bản, do list comprehension tạo bản mới trước khi bỏ bản cũ) + bộ đệm GPTQ (`W.repeat(4)`). Sửa: cache cập nhật tại chỗ; `cache_device()`: nếu model + 3×cache > 60% VRAM thì cache nằm trong RAM host, stream từng layer (~0.2 s/lượt). Test: đường cache-host cho trọng số giống hệt bit.
- **Quy tắc:** Không bao giờ giữ 2 bản của một tensor lớn. Tính `model + cache + tạm` trước khi chạy.

### QL-A12 — Sigma-delta KV chậm 8× do nghẽn khởi chạy kernel
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A12 · 07/12/2026
- **Chuyện gì xảy ra:** 2300 s/cấu hình so với 270 s; `kv-q17b-b2` mất 3 giờ thay vì ~1 giờ.
- **Nguyên nhân:** Hồi quy theo token (2048 bước × 28 layer) bị nghẽn bởi số lần khởi chạy kernel, batch eval chỉ 2. Sửa: cấu hình SD dùng batch ×4 và qchunk 128 (cùng bộ nhớ attention); test NLL không đổi khi đổi batch.
- **Quy tắc:** Vòng lặp Python trên GPU thì đo thời gian mỗi bước. Nếu nghẽn ở khởi chạy kernel thì tăng batch.

### QL-A35 — Phân bổ tier không tái lập được từng bit trên GPU; Llama siêu nhạy với nó
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A35 · 09/12/2026
- **Chuyện gì xảy ra:** Cùng seed, cùng sha calibration, cùng đường E: Fisher output lệch tới ~2% giữa các lần chạy → 0.01–0.03% hàng đổi số bit → Llama-3.2-3B tier PPL 12.62 vs 14.60 (W3g128) và 271 vs 442 (W2g64). Qwen2.5/Phi lệch ≤ 2%. Baseline GPTQ tái lập chính xác. Nhiễu này nằm trong phương sai giữa seed đã gộp ở V11 (làm rộng CI của Llama, khớp với việc C1 fail ở đó).
- **Nguyên nhân:** bf16 backward trên GPU không tất định.
- **Quy tắc:** Dùng Fisher tất định (tích luỹ fp32 / `torch.use_deterministic_algorithms`) hoặc trung bình nhiều lượt Fisher.

### QL-A42 — GPU OOM ở stage theo layer: ngân sách layer thường trú chỉ tính các stage forward (70B dry run v1)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A42 · 09/12/2026
- **Chuyện gì xảy ra:** `load_model_layered(reserve_gb=30)` giữ 34/80 layer Llama-3-70B trên GPU. Eval, Fisher (đỉnh 72.4 GB) và zero-shot qua, rồi `sequential_quantize` OOM trong `cholesky_inverse` (xin 3 GB khi đã cấp 87.5 GB). Tốn ~20 phút RTX và một lần đẩy lại.
- **Nguyên nhân:** Reserve được tính từ forward, không tính working set GPTQ theo layer (H mỗi linear, bản sao trọng số fp32, activation calib) và phân mảnh allocator.
- **Quy tắc:** Đặt `reserve_gb` theo stage tốn bộ nhớ nhất (bộ lượng tử theo layer), không theo eval; 70B trên RTX 96 GB dùng 44 GB. Đặt `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` trong mọi job (đã đặt trong qlab.py trước khi torch khởi tạo CUDA). Dry run phải chạy mọi loại stage của job thật (load, eval, Fisher, quantize theo layer, snapshot/restore, zero-shot).

### QL-A43 — Bộ đệm feature AWQ tính cho model nhỏ; OOM ở 70B (dry run v2)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A43 · 09/12/2026
- **Chuyện gì xảy ra:** Sau sửa A42, GPTQ chạy qua, rồi `awq_transform` OOM. Input layer bắt được nằm trên GPU: 128×2048 token × (3×8192 + 28672) cột bf16 = 28 GB; `x.abs().float().mean(0)` xin thêm 14 + 28 GB tạm. Sửa: khi model offload, feature nằm ở RAM host pinned (100 GB RSS / 177 GB); mọi consumer chuyển từng chunk lên GPU; `x_max` tính bằng tổng cột fp32 theo chunk trên GPU; test offload CPU vẫn bit-identical; model thường trú (≤ 8B) giữ đường code cũ.
- **Nguyên nhân:** A42 tính ngân sách bộ nhớ chỉ từ GPTQ, không kiểm mọi phương pháp theo layer.
- **Quy tắc:** Với mỗi phương pháp theo layer, viết đỉnh bộ nhớ thành công thức (token × width × byte, gồm tạm) và tính ở model lớn nhất trước dry run; dry run chỉ để xác nhận ước lượng.
- Xem thêm: QL-A48

### QL-A44 — Khoảng chênh W2g64 của tier kernel do hoán vị output và mất cân bằng K, không phải "rẽ nhánh"
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A44 · 09/12/2026 (kernel WP1, V14)
- **Chuyện gì xảy ra:** H-SPEED W2g64 fail (RTX 1.216, L4 1.241). Chẩn đoán từng nguyên nhân bằng biến thể `<method>@<opt>` trong bench_v14: (1) không gian autotune không đều (`BLOCK_K = min(BLOCK_K, g)` cho uniform g64 hình (128,64) mà tier g128 không có; sửa: `SP_V14_CONFIGS` thêm (32,64), (128,64), (256,64) cho MỌI phương pháp, uniform nhanh thêm ~20% trên cả 2 GPU, phải công bố baseline được tune lại); (2) hoán vị output ~11% layer trên RTX (tier all-2-bit g128 có/không perm: 1.138 vs 1.024; nạp perm trước vòng K + atomics phân tán `perm_mode="atomic"` → 1.058; sửa hẳn bằng `qgemm_tier_lohi` (unpack 4): w − z = (a − z_lo) + 4(p − z_hi), mặt 2-bit thấp của mọi hàng lưu theo thứ tự gốc như uniform, mục "hi" nhẹ cộng mặt cao 3/4-bit); (3) tile nặng: mục 3/4-bit tốn 1.5–2× mục 2-bit → chia K cân bằng (`+10*level`), mục nặng trước; (4) loại trừ trên RTX: độ trễ block-table, vector hoá, gộp mặt cao vào cùng vòng (nhiều thanh ghi hơn trên sm_89, chậm hơn trên T4, opt-in `unpack=3`). Kết quả (dev, M=1 layer, tune trên `SP_V14_UNPACKS`): W2g64 RTX 1.042 / L4 1.005, W3g128 RTX 1.015 / L4 1.067. Ô W3g128 L4 tệ đi vì không gian rộng tăng tốc uniform nhiều hơn tier; tổng theo linear bằng nhau (tier 0.577 vs uniform 0.595 ms) nhưng layer đồ thị thì không (0.93× vs 0.83× tổng).
- **Nguyên nhân:** Giả định sai về nguồn chậm; tune từng linear riêng lẻ (L2 lạnh) không phải tối ưu của layer.
- **Quy tắc:** Đo chẩn đoán cô lập từng nguyên nhân; cho mọi phương pháp cùng không gian autotune. Hạ tầng: hai tài khoản dự phòng đầu là `t4_only` trong `work/account_rules.json` (cả 2 lần đẩy `QLAB_NO_GPU`); mỗi phiên bench dev tốn ~15 phút quota RTX (boot + pip + compile), không phải 2–3 phút bench (10 phiên = 2.5 h) → kiểm `account_rules.json` trước khi chọn tài khoản, đọc quota (`kg/whoami.py`) sau mỗi 2–3 lần đẩy, gói nhiều biến thể mỗi phiên. Công cụ đếm thanh ghi không cần GPU: `triton.compile(ASTSource, GPUTarget("cuda", 89, 32))` rồi `ptxas -v` đi kèm trên `asm["ptx"]`.

### QL-A47 — Ngân sách token zero-shot quá lớn cho 70B trên GPU
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A47 · 09/12/2026 (V14 L70-B v4)
- **Chuyện gì xảy ra:** `zs_tok_budget` = 262 144 token/forward (128×2048). Một intermediate MLP là 14 GiB ở độ rộng 70B (28 672), có 3 cái sống cùng lúc. Eval PPL ở bs 16 qua; zero-shot OOM. Sửa: 65 536 token (chỉ ảnh hưởng bộ nhớ, giống nhau cho mọi cấu hình 70B; protocol được sửa trước khi có kết quả 70B nào). Chi phí tốc độ nhỏ: tính toán mỗi batch (~22 s) vẫn lớn hơn nhiều 2 s stream host→GPU của layer offload.
- **Nguyên nhân:** Dry run chỉ chấm 20 mục nên batch chưa bao giờ đầy.
- **Quy tắc:** Dry run phải dùng batch size production cho mọi stage có batch, đủ mục để lấp đầy một batch.

### QL-B7 — Mỗi worker trong job 2-GPU lặp lại giai đoạn chung
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B7 · 07/12/2026
- **Chuyện gì xảy ra:** Mỗi worker lặp pass 1/Fisher/κ (wq) hoặc eval bf16 + sinh trace (forq); lãng phí ~20–40% GPU-giờ (đổi lấy thời gian thực ngắn hơn).
- **Quy tắc:** Tách giai đoạn chung (pass 1, Fisher, κ, trace) thành artefact dùng chung (Kaggle dataset/output), các worker chỉ chạy biến thể.

### QL-B12 — κ-calibration tốn ~45% thời gian job
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` B12 · 07/12/2026
- **Chuyện gì xảy ra:** κ-calibration tốn ~4900 s / job q17b trên T4 (≈ 45% thời gian job).
- **Nguyên nhân:** `measure_kappa` chạy toàn bộ mô hình cho mỗi (ma trận, tier): 196×3 forward × 8 chuỗi × 2048 token.
- **Quy tắc:** Cache hidden state ở đầu layer li và chỉ chạy layer li..L (giảm ~2×), hoặc probe 4 chuỗi. κ đơn giản (`_kcal`) lại không thắng `tier_row_fisher_234` — cân nhắc bỏ hẳn κ khỏi pipeline chính.

## Kế thừa từ HMM-Develop — vận hành (8 mục)

### HMM-GAP-3 — (HMM→qlab) Phần chung lặp ở mọi worker, chia biến thể tĩnh làm GPU ngồi chờ
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 3 (L50, L49, L51); `README.md` bảng ưu tiên (2026-12-08)
- **Chuyện gì xảy ra:** Ở qlab, B7: mỗi worker lặp lại pass 1 / Fisher / κ hoặc eval bf16 + sinh trace, phí 20–40% GPU-giờ; `CFG[key][i::nw]` chia tĩnh nên GPU chờ biến thể dài; một worker lỗi làm hỏng cả job.
- **Quy tắc:** Trong `jobs.main()`: `phase_shared` + marker `READY`, hàng đợi file bằng `os.rename`, respawn worker ≤ 2. Trạng thái qlab (README 2026-12-08): **GAP**.

### HMM-GAP-10 — (HMM→qlab) Guard chưa kiểm số GPU, thiếu marker và chưa `kernels pull -m` sau lần push đầu
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 10 (L6, L3, L2)
- **Chuyện gì xảy ra:** Rủi ro lặp lại lỗi kiểu A96 của HMM (29/29 kernel nhầm tầng) và phiên nhận thiếu GPU mà không bị phát hiện.
- **Quy tắc:** Guard kiểm số GPU mong đợi + ghi file marker; chạy `kernels pull -m` sau lần push đầu mỗi tầng. Trạng thái: 01 ghi GAP/MỘT PHẦN; README 2026-12-08 chỉ ghi "guard GPU" cơ bản là ĐÃ CÓ (A14–A21), không nói phần kiểm số GPU/`pull -m`.

### HMM-OPS-06 — (HMM) ~10% phiên RTX/L4 lên máy không có GPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L06; ISSUES A82, A91a, A94a, A96
- **Chuyện gì xảy ra:** Khoảng 10% phiên GPU nhận máy chỉ CPU; một số tài khoản luôn như vậy. HMM sửa bằng `kaggle/gpu_guard.py`.
- **Quy tắc:** Guard GPU là lệnh đầu tiên: in `GPU_OK <names> <count>` hoặc `NO_GPU` rồi `exit 97`, ghi `/kaggle/working/gpu_guard.json`; NO_GPU là lỗi hạ tầng → đẩy lại. qlab: MỘT PHẦN (`QLAB_NO_GPU` → `exit 3`); thiếu `QLAB_EXPECT_GPUS` (RTX ≥ 1, L4 = 4, T4 = 2 → `QLAB_GPU_SHORT`) và file marker.

### HMM-OPS-23 — (HMM) Kết quả lệch giữa các loại GPU và CPU
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L23; ISSUES A84, A48, A68, A72
- **Chuyện gì xảy ra:** NetVLAD L4 vs RTX cosine 0.990; BLAS float32 lệch ~1e-7; `np.logspace` lệch 1 ulp trên CPU AMD; tích float32 lệch bit theo hình dạng ma trận.
- **Quy tắc:** Một bảng so sánh lấy mọi ô từ cùng cấu hình phần cứng/phần mềm; không so float bằng `==` giữa máy. qlab: MỘT PHẦN (A20 ép fp16); thêm `gpu_name`, `torch`, `cuda`, `dtype`, `allow_tf32` vào mỗi dòng `results.jsonl` qua `PROV`, `analyze.py` gắn cờ bảng trộn GPU.
- Xem thêm: HMM-OPS-55, HMM-OPS-73

### HMM-OPS-26 — (HMM) Job nặng CPU rơi xuống T4×2 (4 vCPU) chạy rất chậm
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L26; ISSUES A82 (V9-3: 16 job "learn")
- **Chuyện gì xảy ra:** T4×2 chỉ có 4 vCPU nên job nặng CPU bị hạ tầng xuống T4 chạy rất chậm.
- **Quy tắc:** Job có cờ `no_t4` / `min_vcpu` (trong `make_plan.py`) thì `advance_stage` không hạ xuống T4: giữ RTX/L4 hoặc `FAILED` kèm lý do. qlab: GAP (ứng viên: κ-calibration / sigma-delta, A12, B12).

### HMM-OPS-51 — (HMM) OOM bị coi như unit hỏng làm cháy 291 unit trong 30 s
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L51; ISSUES A61; `kaggle/l4x4/launcher.py`, `worker.py`
- **Chuyện gì xảy ra:** Trên L4×4, OOM bị xử lý như lỗi unit nên 291 unit bị đánh hỏng trong 30 s.
- **Quy tắc:** Worker chết → respawn ≤ 2 lần; heartbeat im 900 s → kill; việc hỏng thả lại hàng đợi ≤ 2 lần; riêng OOM được 6 lần thử, mỗi lần xoá cache và giảm cap một nửa. qlab: GAP (một worker lỗi làm cả job `worker failure`); thêm giám sát `p.poll()` + `OUT/w{i}/hb`, rc −9 → respawn với `QLAB_LOWMEM=1`.

### HMM-OPS-55 — (HMM) TF32 bật ngầm làm lệch số; cần bậc thang precision có cổng
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L55; ISSUES A35; `kaggle/l4x4/task_extract.py`
- **Chuyện gì xảy ra:** PyTorch mặc định bật TF32 cho conv trên Ampere/Ada; RTX PRO 6000 và L4 có TF32, T4 không, nên PPL fp32 có thể lệch giữa tầng.
- **Quy tắc:** Thứ tự bf16 → tf32 → fp32, cổng cosine ≥ 0.999 và láng giềng gần nhất không đổi. qlab: GAP — đặt rõ `torch.backends.cuda.matmul.allow_tf32=False`, `torch.backends.cudnn.allow_tf32=False` trong `qlab.py`, ghi vào `PROV`.

### HMM-OPS-58 — (HMM) Đo giới hạn bộ nhớ trên smoke nhỏ, chạy thật thì đầy VRAM
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L58; ISSUES A61a; PDF2 §6.6
- **Chuyện gì xảy ra:** Oxford đầy VRAM sau 19 phút vì giới hạn bộ nhớ đo trên trường hợp nhỏ.
- **Quy tắc:** Đo trên dataset/model lớn nhất. qlab: ĐÃ CÓ (checklist T4 16 GB; A2/A10/A11); thêm smoke cuối với model lớn nhất của đợt ở ctx đầy đủ, 1 batch.

## Dự án Quantization-AI — mục bổ sung V15–V17 (QL-A49 trở đi, QR-*, QL-G-V16-*; nhánh cũ đặt nhầm cuối nhóm HMM) (3 mục)

### QL-A53 — Job margin (E09) Qwen3-1.7B ở seqlen 2048 OOM trên T4 16 GB
- **Nguồn:** V15, 2026-12-10 19:19 UTC, `v15-mg-q17-s0` trên tài khoản chỉ có T4: `OOM_SUSPECT`, lỗi CUDA OOM (gợi ý expandable_segments).
- **Quy tắc:** job margin/flip tính logits đầy đủ (vocab 151k × 2048 vị trí) cho nhiều cấu hình. Với vocab 150k trở lên ở ctx 2048, đặt `no_t4` (RTX) ngay trong plan; chỉ cho phép T4 khi đã chia logits theo khối. Mọi job sinh logits toàn chuỗi phải được ước lượng bộ nhớ (vocab × ctx × 4 byte × số bản sao) trước khi gắn `t4_ok`.
- **Lặp lại lúc 19:34 (cùng ngày):** sau khi requeue với `no_t4`, orchestrator vẫn đẩy job lên T4, vì nhánh `T4-PREFERRED` chỉ xét `t4_ok`, mà `t4_ok` vẫn còn trong state và plan. **Đã sửa:** `no_t4` luôn thắng `t4_ok` trong `orchestrate.py`; `make_plan_v16.py` xoá `t4_ok` của job margin Qwen3-1.7B. **Quy tắc:** khi đổi loại máy cho một job, phải xoá mọi cờ ngược chiều (`t4_ok`/`t4_only`) ở cả plan lẫn state, và đọc nhánh chọn máy trong orchestrator trước khi requeue.
- _Có ở nhánh: claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f._

### QR-G01 — `torch.linalg.solve` batched crash trên T4 (torch 2.11+cu130, MAGMA getrf)
- **Nguồn:** v175-e00-q17b, 11/12: illegal memory access trong `magma_sgetrf_batched` ở `ckvc/solve.py::ridge_dv`. Trên CPU chạy bình thường.
- **Quy tắc:** hệ tuyến tính nhỏ dạng batch thì giải trên CPU fp64 rồi chuyển lại thiết bị. Trước khi đẩy job lên GPU, chạy thử nhanh mọi phép `torch.linalg` của job trên đúng loại GPU đó.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._

### QR-G02 — Model 3B fp32 bị đẩy sang T4 16 GB nên hết bộ nhớ (OOM)
- **Nguồn:** v175-w1-l32i-s2, 11/12. Cơ chế dự phòng RTX → T4 đẩy Llama-3.2-3B fp32 (12,8 GB) sang T4. Bước log_softmax [T, 128k] fp32 cần thêm 1 GB nên OOM ở document 2. Bước load từ dataset mất 18,5 phút.
- **Quy tắc:**
  - Chỉ cho job chạy dự phòng trên T4 khi đã đánh dấu `t4_ok`: ước tính bộ nhớ đỉnh = model + activation + logits[T, vocab] fp32, phải nhỏ hơn 14 GB.
  - Tính NLL theo từng đoạn, không giữ cả [T, vocab] trong fp32.
- _Có ở nhánh: claude/adoring-knuth-kq9at3._
