> **[kinh_nghiem] Bản chép từ repo cũ** `Quantization-AI-`, `docs/04_experimental_protocol.md` (giống hệt ở mọi nhánh; blob f3ca48d) — quy trình thực nghiệm chuẩn (phương pháp, không chứa kết quả). Đường dẫn bên trong là của repo cũ. Chép ngày 11/12/2026.

# 04 — Quy trình thực nghiệm chuẩn A*

> Mục tiêu: mọi con số trong paper đều (1) trả lời một câu hỏi cụ thể, (2) so sánh công bằng,
> (3) tái lập được từ một commit + config + seed, (4) có độ bất định được báo cáo.

---

## 1. Hạ tầng thực nghiệm (dựng từ tuần 1, dùng chung cho mọi hướng)

### 1.1 Cấu trúc mã nguồn

```
qlab/
  configs/                 # Hydra/YAML: model × method × format × eval
  qlab/
    formats/               # INT(k) sym/asym, group/channel/tensor; FP8 E4M3/E5M2; MXFP4/MXFP6/MXFP8; NVFP4;
                           # mỗi format = hàm quantize/dequantize "fake-quant" + mô tả bit thật (bits/weight kể cả scale)
    transforms/            # Hadamard (full/blockwise), learned rotation, smoothing, permutation
    methods/               # rtn, gptq, awq, quarot, spinquant, flatquant, ... + phương pháp mới
    calib/                 # bộ dữ liệu hiệu chuẩn, sinh dữ liệu on-policy, cache activations
    eval/                  # ppl, lm-eval wrapper, reasoning harness (vLLM), long-context, KL/flip-rate
    perf/                  # benchmark latency/throughput/memory/energy, roofline
    analysis/              # Hessian, phân phối, outlier, feature attribution
  scripts/                 # entrypoints một dòng cho từng bảng trong paper
  results/                 # parquet: run_id, git_sha, config_hash, seed, metric, value, ci_low, ci_high
  notebooks/               # chỉ để vẽ hình; không chứa logic tính toán
  tests/                   # unit test cho format (bit-exact so với tham chiếu), cho tính bất biến của transform
```

### 1.2 Kỷ luật tái lập

- **Pin phiên bản**: `torch`, `transformers`, `lm-eval`, `vllm`, kernel libraries; Docker image có digest.
- **Mỗi run** ghi: git SHA, config đầy đủ (đã resolve), seed, hash calibration set, GPU/driver/CUDA, thời gian chạy, chi phí GPU-giờ.
- **Kết quả** ghi vào bảng parquet duy nhất; hình và bảng LaTeX sinh tự động từ đó (`scripts/make_tables.py`). Không chép tay số.
- **Kiểm thử đơn vị** cho mọi format: so khớp bit-exact với tham chiếu (ví dụ OCP MX spec, NVFP4 spec, kernel thật) trên tensor ngẫu nhiên và tensor thật.
- **Kiểm tra "fake-quant ≡ real-quant"**: với ít nhất một cấu hình mỗi format, đánh giá bằng kernel thật (vLLM/TensorRT-LLM/llama.cpp) và xác nhận accuracy trùng khớp (sai lệch nằm trong nhiễu).
- **Theo dõi**: W&B hoặc MLflow; nhãn `hypothesis_id` để truy ngược từ thẻ giả thuyết.

## 2. Lựa chọn mô hình

Chọn theo **trục đa dạng**, không theo độ nổi tiếng. Ma trận tối thiểu cho paper chính:

| Trục | Lựa chọn đề xuất (xác minh lại phiên bản mới nhất tại thời điểm chạy) | Vai trò |
|---|---|---|
| Họ dense chuẩn | Llama-3.1-8B / 70B, Llama-3.2-1B/3B | So sánh trực tiếp với văn liệu (đa số paper báo cáo trên Llama) |
| Họ dense hiện đại | Qwen3 (0.6B → 32B), Gemma 3 (1B → 27B) | Tổng quát hoá; Qwen nổi tiếng khó lượng tử hoá hơn (outlier lớn) |
| Model reasoning | DeepSeek-R1-Distill-Qwen-1.5B/7B/14B/32B, Qwen3 thinking mode, QwQ-32B | Tác vụ sinh dài, test-time compute |
| MoE | Qwen3-30B-A3B, gpt-oss-20b/120b (gốc MXFP4), DeepSeek-V2-Lite/V3 (nếu đủ tài nguyên) | Phân bố expert không đều, định dạng gốc low-bit |
| Model mở hoàn toàn | OLMo 2 (7B/13B, có checkpoint trung gian + dữ liệu) / Pythia | Nghiên cứu cơ chế theo số token huấn luyện; tránh nhiễm dữ liệu |
| Ngoài LLM (khi cần tổng quát) | DiT/FLUX.1 (sinh ảnh), ViT/DeiT, Mamba-2/hybrid | Chứng minh insight không riêng cho LLM |
| On-device | Llama-3.2-1B/3B, Qwen3-1.7B/4B, Gemma 3 1B/4B | Ràng buộc NPU (INT4/INT8/INT16 tĩnh) |

Quy tắc: kết quả chính trên **≥ 3 họ model × ≥ 2 quy mô**; một quy mô ≥ 30B nếu claim liên quan đến scaling.

## 3. Dữ liệu và benchmark

### 3.1 Hiệu chuẩn (calibration)
- Mặc định văn liệu: 128 chuỗi × 2048 token từ C4 hoặc WikiText-2 (báo cáo để so sánh).
- Bắt buộc báo cáo **độ nhạy với calibration** (nguồn, kích thước 32 → 1024, seed). Calibration là biến số, không phải hằng số.
- Tách bạch nghiêm ngặt calibration ↔ test (không dùng WikiText-2 train để hiệu chuẩn rồi báo cáo PPL WikiText-2 mà không ghi rõ).

### 3.2 Đánh giá chất lượng (theo tầng, rẻ → đắt)

| Tầng | Chỉ số | Công cụ | Ghi chú |
|---|---|---|---|
| T0 – Proxy rẻ | KL(FP16 ‖ Q) trên token held-out, flip rate top-1, PPL WikiText-2/C4 | tự viết | Dùng để lặp nhanh. Không bao giờ là bằng chứng duy nhất |
| T1 – Zero-shot | ARC-e/c, HellaSwag, PIQA, WinoGrande, BoolQ, LAMBADA | lm-evaluation-harness (pin version) | Báo cáo từng tác vụ + trung bình |
| T2 – Kiến thức & suy luận ngắn | MMLU / MMLU-Pro, GSM8K (CoT), TriviaQA/PopQA (đuôi tri thức) | lm-eval | Đuôi tri thức thường hỏng trước tiên |
| T3 – Sinh dài / reasoning | MATH-500, AIME 2024/2025, GPQA-Diamond, LiveCodeBench | vLLM + harness tự viết | pass@1 trung bình k ≥ 8 mẫu; báo cáo **độ dài đầu ra** và **tỉ lệ không kết thúc** |
| T4 – Ngữ cảnh dài | RULER (4K → 128K), LongBench v2 | official | Bắt buộc nếu đụng KV cache/activation |
| T5 – Chat/instruction | IFEval, Arena-Hard / AlpacaEval 2 (judge cố định) | official | Chỉ cho cấu hình cuối |
| T6 – Đa ngôn ngữ & an toàn | MGSM, Global-MMLU (có tiếng Việt), tỉ lệ từ chối trên bộ prompt độc hại chuẩn | official | Lượng tử hoá có thể làm lệch hành vi an toàn |

### 3.3 Đánh giá hiệu năng hệ thống (bắt buộc cho claim "thực tế")

| Chỉ số | Cách đo | Chế độ |
|---|---|---|
| Bộ nhớ | bits/weight hiệu dụng (kể cả scale, zero-point, codebook, phần high-precision), bộ nhớ đỉnh GPU | — |
| Latency | TTFT, TPOT (ms/token), end-to-end | batch 1 (edge/interactive) và batch 16–256 (serving) |
| Throughput | token/s ở độ dài prompt/đầu ra cố định | vLLM / SGLang / TensorRT-LLM |
| Năng lượng | Joule/token qua NVML (hoặc thư viện Zeus), RAPL cho CPU, Qualcomm AI Hub / Snapdragon Profiler cho NPU | ghi nhiệt độ, tần số khoá cố định |
| Chi phí trên câu trả lời đúng | (số token sinh × chi phí/token) / accuracy | **bắt buộc cho model reasoning** |
| Chi phí lượng tử hoá | GPU-giờ, bộ nhớ đỉnh khi lượng tử hoá | so với baseline |

Phần cứng tham chiếu: 1 GPU tiêu dùng (RTX 4090/5090), 1 GPU datacenter (H100/H200), 1 GPU Blackwell (B200/RTX 50xx — cho FP4 thật), CPU (llama.cpp), và nếu có thể một thiết bị Snapdragon (qua Qualcomm AI Hub). Mọi claim tốc độ kèm phân tích **roofline** (memory-bound hay compute-bound).

## 4. Baseline

Nguyên tắc: (1) dùng code chính thức hoặc cài đặt trong thư viện chuẩn (llm-compressor, GPTQModel, torchao, ModelOpt);
(2) tune công bằng; (3) cùng calibration set; (4) cùng định dạng bit thật (so sánh ở **bits/weight hiệu dụng bằng nhau**).

| Nhóm | Baseline tối thiểu |
|---|---|
| Weight-only uniform | RTN, GPTQ (act-order), AWQ, OmniQuant hoặc EfficientQAT (nếu có huấn luyện) |
| Weight-only phi đồng nhất / VQ | QuIP#, AQLM, QTIP, (GPTVQ) — cho chế độ ≤ 3 bit |
| W4A4 / W4A8 | SmoothQuant, QuaRot, SpinQuant, FlatQuant, (DuQuant/OSTQuant) |
| FP4 vi định dạng | RTN-MXFP4/NVFP4, GPTQ trên FP4, MR-GPTQ (nếu có code), biến thể Hadamard theo khối |
| KV cache | KIVI, KVQuant, QuaRot-KV, (TurboQuant/QJL nếu liên quan) |
| QAT/distillation | LLM-QAT, EfficientQAT, ParetoQ (cấu hình ≤ 2 bit) |

Tái hiện trước khi dùng: sai lệch ≤ 0.1 PPL hoặc ≤ 0.5 điểm accuracy so với số báo cáo; nếu không đạt, ghi rõ và liên hệ tác giả/mở issue.

## 5. Thống kê và báo cáo độ bất định

- **Seed hiệu chuẩn**: ≥ 3 seed cho mọi bảng; ≥ 5 cho bảng chính. Báo cáo mean ± std.
- **Benchmark có lấy mẫu** (reasoning): pass@1 trung bình trên k mẫu; khoảng tin cậy bootstrap 95% theo câu hỏi.
- **So sánh cặp**: paired bootstrap / McNemar theo từng câu hỏi khi so phương pháp A vs B trên cùng tập.
- **Hiệu chỉnh đa so sánh**: khi báo cáo "thắng trên X/Y tác vụ", dùng Holm–Bonferroni hoặc báo cáo kích thước hiệu ứng.
- Không báo cáo chữ số thập phân vượt quá độ chính xác thống kê.

## 6. Bộ thí nghiệm chuẩn cho mỗi phương pháp mới

| Loại | Câu hỏi trả lời | Thiết kế tối thiểu |
|---|---|---|
| **Main results** | Có tốt hơn SOTA ở điều kiện được xác định rõ không? | ≥ 3 họ model × ≥ 2 quy mô × ≥ 2 mức bit/định dạng × T1–T3 |
| **Ablation** | Thành phần nào gây ra cải thiện? | Bỏ từng thành phần; thay bằng phiên bản "ngây thơ"; thêm từng thành phần vào baseline |
| **Sensitivity** | Kết quả có bền với siêu tham số và calibration không? | Quét 1 chiều quanh mặc định cho từng siêu tham số; calibration nguồn/kích thước |
| **Scalability** | Hành vi theo quy mô model, độ dài chuỗi, số bit? | Đường cong theo 0.5B → 70B; theo bit 2 → 8; theo context 4K → 128K |
| **Generalization** | Có đúng ngoài cấu hình chính không? | Họ model khác, tác vụ khác (đa ngôn ngữ, code), kiến trúc khác (MoE, DiT, SSM), định dạng khác (INT vs FP4) |
| **Efficiency** | Trả giá gì? | Chi phí lượng tử hoá, overhead suy luận đo bằng kernel thật, bộ nhớ |
| **Failure cases** | Khi nào phương pháp hỏng? | Tìm chủ động: bit rất thấp, model "khó" (Qwen, đã over-train), calibration lệch miền, sinh rất dài |
| **Mechanism / sanity** | Phương pháp có hoạt động vì lý do được claim không? | Kiểm tra trung gian (ví dụ: đại lượng lý thuyết dự đoán có thực sự giảm không) |

## 7. Ngân sách tài nguyên (ước lượng, GPU-giờ H100)

| Hạng mục | Ước lượng |
|---|---|
| Tái hiện baseline (P1) | 150–300 |
| Pilot 72 giờ × 3 hướng (P2) | 100–200 |
| Đào sâu (P3) | 800–1,500 |
| Thực nghiệm chính + ablation (P4) | 1,500–3,000 |
| Rebuttal dự phòng | 300–500 |
| **Tổng** | **~3,000–5,500 GPU-giờ H100** (≈ 2–4 GPU H100 liên tục trong 5 tháng) |

Đánh giá reasoning (T3) là khoản đắt nhất: một lượt AIME + MATH-500 + GPQA với k = 8 mẫu, độ dài tới 32K token trên model 7B ≈ 8–15 GPU-giờ. Do đó dùng thiết kế phân tầng: T0–T2 cho lặp nhanh, T3 chỉ cho cấu hình đã qua sàng lọc.

Nếu chỉ có **1–2 GPU 24–48GB**: giới hạn ở model ≤ 14B (≤ 32B với weight-only + offload), dùng model reasoning 1.5B–7B, bỏ 70B khỏi bảng chính và thay bằng phân tích scaling 0.5B → 14B.

## 8. Điều kiện tiếp tục / điều chỉnh / dừng một hướng (định trước)

| Tín hiệu sau thí nghiệm | Quyết định |
|---|---|
| Hiệu ứng ≥ 2× độ lệch chuẩn giữa seed, lặp lại trên ≥ 2 họ model | **Go**: mở rộng quy mô |
| Hiệu ứng có nhưng chỉ ở 1 họ model / 1 cấu hình | **Adjust**: tìm điều kiện xuất hiện (đó có thể là insight); giới hạn claim |
| Oracle (cận trên lý tưởng) cũng không cải thiện | **Kill** giả thuyết; ghi negative result |
| Cải thiện accuracy nhưng overhead suy luận > 15% mà không có đường fuse | **Adjust** sang thiết kế fuse được hoặc **Kill** |
| Paper trùng xuất hiện | Quy trình scoop (`00_overview.md` §6) |
