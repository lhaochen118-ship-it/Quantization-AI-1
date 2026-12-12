# Kế hoạch triển khai — Quantization AI Execution Plan V0.2

Nguồn: `Quantization_AI_Agent_Execution_Plan_V0.2_Package.zip` (PDF, job matrix, test cases, agent instructions).
Gói V3.1 không phải kế hoạch chạy, nhưng vẫn là **đầu vào** của job W0-01 (Z00: kiểm tra toàn vẹn archive) và W1-07 (L01: đối chiếu bằng chứng của CDQ/AKV/REQ cũ).
Trạng thái: **chưa có job nào được chạy.** File này là kế hoạch, không phải kết quả.

## 1. Quy định bắt buộc (tóm tắt)

1. **24 job / 109 test case / 4 wave** (5 + 7 + 6 + 6). Test case là các bước kiểm tra bên trong một job, không phải job GPU riêng.
2. **Quy tắc 70%:** một job bị đẩy xuống wave sau nếu một parent cùng wave chiếm ≥70%, hoặc tổng các parent cùng wave chiếm ≥70%. V0.2 đã thiết kế sẵn để không có phụ thuộc trong cùng wave, nên mọi job của một wave chạy song song được, chỉ bị giới hạn bởi tài nguyên.
3. **Không chạy job sớm hơn wave của nó** chỉ vì còn GPU trống. Không có rào chắn toàn cục: mỗi track mở wave sau ngay khi gate cục bộ của nó PASS.
4. **Cắt nhánh theo track:** gate FAIL chỉ chặn hậu duệ của chính nó. Z00 FAIL chặn các job phụ thuộc repo; Z01 FAIL chỉ dừng track bị ảnh hưởng; L02→L05, L03→L06, L04→L07.
5. **PASS ≠ exit code 0.** Một PASS phải có `gate_evidence.json` ghi tiêu chí, số đo và hash của artifact.
6. **Cấm quét Cartesian hay quét siêu tham số ngẫu nhiên.** Chỉ chạy các case đã khai báo trước. Lỗi hạ tầng được retry 1 lần với cấu hình giống hệt; thất bại khoa học thì không retry. Nếu kết quả mơ hồ: thiết kế một chẩn đoán phân biệt, ghi giả thuyết và điều kiện dừng, rồi xin duyệt.
7. **Mỗi job phải xuất:** `job_manifest.json`, `gate_evidence.json`, `report.md`, metric thô, stdout/stderr, thời gian và tài nguyên, cùng báo cáo byte vật lý (codes, scales, zeros, padding, metadata, workspace).
8. **Giữ mọi kết quả âm hoặc null.** Không ghi đè lần chạy cũ. Không gọi kết quả toy là kết quả LLM, không gọi oracle là deployable, không tuyên bố novelty hay NeurIPS khi chưa có bằng chứng.
9. Cuối mỗi wave cần có: DAG và trạng thái, quyết định gate, hash, memo continue/kill/pivot, số job còn lại.

## 2. DAG và ước tính GPU (GPU-giờ, theo plan)

| Wave | Job | GPU-h (plan) | Chạy ở đâu |
|---|---|---|---|
| 0 | Z00 archive, Z01 prior-art, A00 SOQ symmetry, B00 KCQ contract, C00 CQS bound | 0 | CPU: container Claude Code |
| 1 | Z02 reconcile, Z03 baseline harness (1–3), Z04 novelty, A01 (0–1), B01 (0–1), C01 (0–1), L01 legacy audit | 1–6 | Z03, A01, B01, C01 trên Kaggle; phần còn lại trên CPU |
| 2 | A02 SOQ orbit (1–3), B02 KCQ parity (1–3), C02 CQS tightness (1–3), L02 CDQ (2–5), L03 AKV (2–6), L04 REQ (2–6) | 9–26 | Kaggle, 6 job song song |
| 3 (có điều kiện) | A03 (6–16), B03 (6–16), C03 (3–10), L05 (4–10), L06 (6–14), L07 (6–14) | 31–80 | Kaggle, chỉ chạy nhánh có gate Wave 2 PASS |
| **Tổng** | | **41–112** | |

Các ước tính trong plan có vẻ giả định GPU cỡ A100. Kaggle chỉ cho T4×2 hoặc P100 16 GB. T4 không có BF16 native và chậm hơn A100 khoảng 3–4 lần, nên ước tính thực tế trên Kaggle là:
- Wave 1 + 2: khoảng 30–100 giờ GPU Kaggle.
- Wave 3 (nếu tất cả 6 nhánh đều PASS, khả năng thấp): thêm khoảng 90–240 giờ.

Các con số này chỉ là ước tính kế hoạch. Phải cập nhật lại sau lần profiling thật đầu tiên ở Z03.

## 3. Số tài khoản Kaggle

Hạn mức Kaggle cho mỗi tài khoản: khoảng 30 giờ GPU/tuần, mỗi session tối đa 12 giờ, cần xác minh số điện thoại.

**Đề xuất: 3 tài khoản** (tối thiểu 2, tối đa hữu ích là 6).

| Acc | Wave 1 | Wave 2 | Wave 3 (nếu PASS) |
|---|---|---|---|
| #1 | Z03 baseline harness (critical path, chặn mọi job model-level) | L02 CDQ, A02 SOQ | L05, A03 |
| #2 | A01, C01 | L03 AKV, C02 CQS | L06, C03 |
| #3 | B01 kernel contract | L04 REQ (MoE, cần nhiều VRAM nhất), B02 KCQ | L07, B03 |

- 3 acc cho khoảng 90 giờ/tuần: Wave 1 + 2 xong trong khoảng 1 tuần, Wave 3 thêm khoảng 1–3 tuần tùy số nhánh còn sống.
- 6 acc cho phép chạy cả 6 job Wave 2 cùng lúc. Lợi ích chỉ là rút ngắn thời gian, không tăng chất lượng bằng chứng.
- **Lưu ý ToS Kaggle:** mỗi người chỉ được có một tài khoản. Các acc phải thuộc những thành viên thật trong nhóm, không được tạo nhiều acc cho một người để lách hạn mức.

## 4. Rủi ro kỹ thuật cần biết trước

- **KCQ (B01/B02/B03):** T4 là sm75. Nhiều kernel low-bit native (ví dụ Marlin) yêu cầu sm80 trở lên. Nếu không có backend native phù hợp trên T4, B01 phải ghi rõ phạm vi software-only (TC-B01-05), và B03 không được claim deployment.
- **REQ (L04/L07):** cần một mô hình MoE. OLMoE-1B-7B ở BF16 khoảng 14 GB, vừa với T4×2 (2×15 GB). Mixtral không vừa nếu không lượng tử hóa.
- **Model gated (ví dụ Llama):** dùng HF token, lưu trong **Kaggle Secrets** (`HF_TOKEN`). Không ghi token vào notebook, code hay repo.
- Mạng của container Claude Code không truy cập được huggingface.co, nên mọi việc tải model diễn ra trên Kaggle.

## 5. Trình tự thực thi

1. **Ngay bây giờ, trên CPU, không cần Kaggle:** chạy Wave 0 (Z00, Z01, A00, B00, C00), kèm theo L01, Z02 và Z04 vì chúng không cần GPU. Viết code harness cho Z03 và các notebook Kaggle.
2. **Khi đã có acc Kaggle:** chạy Z03 trước tiên, vì gate G2 của nó chặn mọi job model-level. Song song chạy A01, B01, C01.
3. Mỗi track mở Wave 2 ngay khi gate của chính nó PASS. Cập nhật `state.json` và evidence sau mỗi sự kiện.
4. Wave 3 chỉ dành cho nhánh có gate Wave 2 PASS. Kết thúc bằng evidence ledger, negative-results atlas, gói tái lập và khuyến nghị paper/no-go.

Mỗi track làm trên nhánh `claude/peaceful-gauss-34l8bh`, artifact lưu theo `runs/<job_id>/<timestamp>/`.
