# Trích phần CHIA VIỆC / NHỊP VẬN HÀNH từ PIPELINE V15, V17 (repo cũ)

> **[kinh_nghiem]** Trích nguyên văn (đã ẩn danh) từ repo cũ, nhánh `17`: `experiments/qlab_docs/PIPELINE_V15.md` §0, §1, §3 (cũng có ở `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f`) và `experiments/qlab_docs/PIPELINE_V17.md` §0, §3, §4, §5 (chỉ có ở `17`). Bỏ phần bản đồ thí nghiệm/DAG của phương pháp cũ (PIPELINE_V15 §2, §4; PIPELINE_V17 §1, §2). Tên thí nghiệm (E01, v15-wq…) giữ lại chỉ để hiểu ví dụ.

## A. PIPELINE_V15.md

### 0. Tài nguyên thực tế (đo 10/12, 15:40 UTC)

| Nhóm | Tài khoản | GPU | Ghi chú |
|---|---|---|---|
| R (RTX) | acc04, acc05, acc07, acc08, acc09, acc10, acc11, acc12 | RTX PRO 6000 (96 GB) — đã vào `generalist-gaming-agent` | **Không** tài khoản nào có L4 (`gemma-4-developer-agent` = False), nên vòng L4 bị loại tự động (EXCLUDE) |
| T (T4) | acc01, acc02 (T4-only theo quy tắc), acc03, acc06 (không có grant) | T4 ×2, có internet | Job `t4_ok` + job cần internet |
| D (dataset) | acc13 | — (hết quota) | Chủ dataset public `qlab-assets`, `qlab-shared-v14`, `qlab-shared-v15` (T5) |

- Quota: R ≈ 8 × 30 = 240 GPU-h, T ≈ 110 GPU-h; **làm mới 12/12 00:00 UTC** (≈ 32 h nữa) → quota chưa dùng trước mốc này bị mất. Ưu tiên tuyệt đối: có job chạy trên 16 slot RTX trong vài giờ tới.
- CPU: 13 × 5 = 65 phiên CPU Kaggle (staging, phân tích). CPU Claude chỉ để điều phối, test, dựng kernel.

### 1. Nguyên tắc tối ưu thời gian của pipeline

1. **Không có cổng chặn cứng ở tầng 0.** E00 (tái lập V14) được gộp vào job đầu tiên của E01 (Llama-3-8B W3g128 seed 0 có sẵn `gptq`, `gptq_noact`, `tier_row_fisher_234`). Một bộ kiểm tự động so số với `results_v14.json` ngay khi job xong; trượt thì dừng các job cùng họ chưa chạy (không giữ hàng đợi chờ).
2. **Một job = một (mô hình, ô, seed), mọi biến thể dùng chung pass 1 + Fisher** (QL-B7). Các biến thể của E01 (đối chứng), E03 (tập bit), E20(a) (quy tắc phân bổ) chỉ khác ở bước phân bổ → thêm vào cùng job thay vì job riêng. Tiết kiệm ≈ 60% GPU-h so với chạy riêng.
3. **`job_multi`**: 3 seed của cùng (mô hình, ô) chạy song song trong một phiên RTX 96 GB (QL S11, trùng từng bit với chạy riêng). Mỗi phiên tốn ≈ 15 phút khởi động, nên gom việc là bắt buộc.
4. **Tái sử dụng kết quả đã có**: SliM-LLM (V13/V14, cùng seed, cùng calib) không chạy lại; chỉ chạy lại GPTQ/tier để có NLL theo cửa sổ ghép cặp và để kiểm E00.
5. **Staging trên CPU Kaggle, song song**: trọng số Llama/Qwen2.5 (không được đăng public) → kernel private trên từng tài khoản R (5 slot CPU mỗi tài khoản). Model Apache (Qwen3) lấy từ dataset public sẵn có.
6. **Đẩy job theo luồng (streaming), không theo đợt**: job nào đủ điều kiện (tài sản sẵn, phụ thuộc đạt) là đẩy ngay vào slot trống; tầng sau mở tự động khi cổng của tầng trước được đánh giá.
7. **Theo dõi bằng lịch đánh thức** (`send_later`), khoảng cách theo thời gian job thật; không poll trong turn.

### 3. Thứ tự đẩy (luồng)

```
t=0   CPU: staging llama3-8b, qwen25-3b trên 8 tài khoản R (16 kernel); 70B p0..p9 trên 2 tài khoản R (20 kernel);
           qlab-shared-v15 (pretok Qwen3, dữ liệu E07/E08) trên acc13.
      GPU T4: v15-ao (E19), v15-kv Qwen3-1.7B-Base, v15-kd Phi-3.5 — không cần staging (internet).
      GPU RTX: v15-wq / v15-w4 / v15-kd / v15-kv cho Qwen3-4B-Base (dataset public, chạy được ngay).
t≈1h  Staging 8B/3B xong → v15-wq, v15-w4, v15-kd, v15-kv, v15-aw cho Llama-3-8B, Qwen2.5-3B.
t≈3h  Staging 70B xong → v15-l70 (2 seed, 2 tài khoản).
t≈2–4h Kết quả đầu tiên → kiểm E00 tự động; tầng 1b (v15-mg, v15-tts, v15-rl) được đẩy khi code xong.
Sau K1/K2/K4/K5/K6: mở tầng 2 theo bảng §VI.4.
```

## B. PIPELINE_V17.md

### 0. Nguyên tắc tiết kiệm thời gian (áp dụng cho mọi wave)

1. **GPU chỉ làm việc bắt buộc phải có GPU:** backward lấy Fisher, GPTQ, đo NLL thật.
   - Mọi thứ còn lại chạy trên CPU từ các dump: estimator mới, phương án, regret proxy, contrast, bootstrap, chọn ứng viên.
   - Thứ tự ưu tiên CPU: CPU Kaggle trước, CPU container sau.
2. **Một lần dump, dùng nhiều lần:**
   - `fisher_seqZ__*.pt` (u_s bf16 + T_s) và `dr_curves.pt` (E, F) đủ để tính offline phương án của *mọi* estimator β, CIR, MoM, trimmed, directional median ở *mọi* ngân sách bit.
   - E và F không phụ thuộc ô W2/W3 (tier group 128), nên mỗi (model, seed) chỉ dump một lần.
3. **Một lượt backward cho mọi estimator:** `agg="multi"`.
4. **Ứng viên CPU chạy lại trên GPU qua `tierPlan__<name>`:** bitmap được đưa vào Kaggle dưới dạng dataset. Job GPU chỉ còn quantize + eval, không tính lại Fisher.
5. **Gộp thí nghiệm có chung bước đắt:** E01 + E02 + E03 nằm trong cùng job. Gate E01 vẫn xét trước khi dùng kết quả.
6. **Song song tối đa:** orchestrator lấp slot ngay khi trống (2 GPU + 5 CPU mỗi tài khoản), tải kết quả ở nền, không sleep/poll trong lượt chat. Kiểm tra định kỳ bằng lịch hẹn.
7. **Release xanh trước mỗi lần đẩy:** `release.py`, gồm `test_v17.py`.

### 3. Chia việc CPU

- **CPU Kaggle** (tối đa 5 phiên mỗi tài khoản):
  - job cần model: E06, E07 bản nhỏ;
  - phân tích nặng trên dump lớn, đóng gói thành job `kind: cpu` có dump đính kèm dưới dạng dataset.
- **CPU container:** việc cần vòng lặp nhanh với người viết code: debug, test, `analyze_v17.py`, phân tích nhỏ trên kết quả JSON.

### 4. Nhịp vận hành

- Lịch kiểm tra mỗi giờ (lịch hẹn của phiên). Mỗi lần:
  - kiểm tra orchestrator còn sống, khởi động lại nếu chết (QL-A57);
  - chạy `analyze_v17.py`;
  - đọc gate;
  - commit kết quả và findings;
  - đẩy wave tiếp theo khi gate cho phép.
- Không sleep hay poll trong lượt chat (QL-A60).

### 5. Ngân sách

- **W1:** 56 GPU-h ước tính, giữ dự phòng ×1,3, tức khoảng 73 h.
- **W2:** khoảng 60–90 GPU-h. Phần lớn là quantize + eval các ứng viên; E11 khoảng 15 h.
- **W3–W4:** quyết định sau Gate A/B. Trần theo PDF: 2.160 h + 540 h dự phòng, chỉ dùng khi có nhu cầu chính đáng.
