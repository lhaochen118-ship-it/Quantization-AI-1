# Cách làm hay — Code, test, số học

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 14 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (9 mục)

### CQ-5 — Kiểm code hướng C bằng bản tham chiếu và số công bố
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` Code & dữ liệu, Kết quả · 10/12/2026
- **Cách làm:** `cq.py` cài GPTQ fp64 khớp IST-DASLab tới 1e-10, có 17 unit test (`test_cq.py`). FP PPL WikiText-2 ctx2048 khớp công bố: Qwen3-0.6B 20.953, Qwen3-1.7B 16.670, Llama-3.2-1B 9.750.
- **Quy tắc:** Trước khi đo phương pháp mới, đối chiếu baseline FP và bản cài tham chiếu với số công bố; chỉ chạy diện rộng khi khớp.
- Xem thêm: VQ-14

### HMMREF-L3 — Test vét cạn trước khi tin filter
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 3 · 27/11/2026
- **Cách làm:** `tests/test_hmm_core.py` vét cạn đường đi (M=3, K=2, T=4; bảo toàn khối lượng) bắt được mọi sai lệch bảo toàn khối lượng; được mở rộng khi thêm emission vận tốc. Đây là Gate G0, chạy trước mọi thí nghiệm.
- **Quy tắc:** Với thuật toán suy luận xác suất, viết test vét cạn trên bài toán tí hon và mở rộng test mỗi khi thêm thành phần mới.

### QL-A29 — Mở rộng sang kiến trúc mới (Phi-3 fused qkv/gate_up): không giả định tên lớp Linear
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A29
- **Cách làm:** Phi-3.5 dùng `qkv_proj` và `gate_up_proj` gộp; LINEAR_GROUPS cứng kiểu Llama sẽ bỏ sót lớp mà vẫn chạy được. `configure_arch(model)` chọn nhóm theo `model_type` và kiểm tập nn.Linear của mọi decoder layer khớp đúng, lệch → RuntimeError ngay từ đầu. Thêm `test_jobs_smoke.py` (job_wq đầu-cuối trên model ngẫu nhiên tí hon qwen3/llama/qwen2/phi3, seed, tier_group, gptq_noact) gắn vào `release.py`, chạy trong thư mục tạm, không bao giờ trong repo. Seed calib và `tier_group` thành tham số cfg, ghi vào PROV. Model licence hạn chế (Llama-3.2, Qwen2.5-3B) không đưa vào dataset public, dùng kernel asset PRIVATE theo từng tài khoản (`QLAB_LOCAL_ROOT` nhiều root).
- **Quy tắc:** Khi thêm kiến trúc, kiểm tường minh tập lớp được lượng tử hoá so với model thật và fail sớm nếu lệch; có smoke đầu-cuối cho mỗi họ kiến trúc.

### QL-CHK-1 — Kiểm cú pháp và đọc lại diff sau mọi sửa đổi
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 1
- **Cách làm:** `python3 -c "import ast; ast.parse(...)"` và đọc lại diff vùng sửa (decorator, thụt dòng).
- **Quy tắc:** Không đẩy job khi chưa qua `ast.parse` và chưa đọc lại vùng sửa.
- Xem thêm: QL-A1, QL-A4

### QL-CHK-2 — Release gate trước khi đẩy
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 2
- **Cách làm:** `python3 release.py` phải báo `released … sha256=…` (toàn bộ `test_qlab.py` qua).
- **Quy tắc:** Chỉ đẩy job từ bản release đã qua toàn bộ test.
- Xem thêm: QL-B1

### QL-CHK-3 — Smoke đến hết và kiểm histogram phân bổ
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` CHECKLIST mục 3
- **Cách làm:** Biến thể mới phải chạy smoke đến hết (có dòng `RESULT`) và histogram phân bổ hợp lý (tier 0 < 5%).
- **Quy tắc:** Không đẩy biến thể khi smoke chưa có `RESULT` hoặc tier 0 ≥ 5%.
- Xem thêm: QL-A3

### QL-NUM-1 — Phòng tràn số fp16 trên T4 khi nạp model
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §"Rủi ro số học đã phòng trước" mục 1 · 07/12/2026
- **Cách làm:** `load_model` chạy thử 1024 token. Có giá trị không hữu hạn thì nạp lại fp32 (nếu vừa bộ nhớ), không vừa thì dừng hẳn.
- **Quy tắc:** Không bao giờ báo số rác: kiểm finite ngay sau nạp model và có đường lui hoặc dừng.

### QL-NUM-2 — Phòng underflow gradient fp16 trong Fisher
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` §"Rủi ro số học đã phòng trước" mục 2 · 07/12/2026
- **Cách làm:** Nhân loss với hệ số tĩnh S = 256 rồi chia Fisher cho S², kiểm Fisher hữu hạn. Test so sánh fp16 với fp32 (sai lệch < 5%).
- **Quy tắc:** Phép tính gradient fp16 phải có loss scaling và test đối chiếu fp32.
- Xem thêm: QL-A22 (scale tĩnh 256 sau đó gây tràn trên RTX)

### VQ-14 — Kiểm code bằng số công bố
- **Nguồn:** `handoff/HANDOFF_RESEARCH.md` §5 mục 3 · 10/12/2026
- **Cách làm:** FP PPL Qwen3-0.6B 20.953, Qwen3-1.7B 16.67, Llama-3.2-1B 9.75; GPTQ fp64 khớp IST-DASLab tới 1e-10; công thức sai số vector (hướng B) khớp 0.97–1.10.
- **Quy tắc:** Mọi pipeline mới phải tái lập được số công bố hoặc khớp bản tham chiếu trước khi dùng cho kết luận.
- Xem thêm: CQ-5

## Kế thừa từ HMM-Develop — vận hành (4 mục)

### HMM-OPS-71 — (HMM) Test orchestrator bằng Kaggle giả lập có đồng hồ tiêm vào
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L71; `research/sched/test_gpu_dispatch.py` (21 kịch bản), `test_sched.py`; `FakeBackend`
- **Cách làm:** Kịch bản gồm rate-limit, NO_GPU, gpu_limit, push lỗi, job chậm, crash rồi resume; `FakeBackend` assert không vượt slot.
- **Quy tắc:** qlab: MỘT PHẦN (A15, `otest` B10) — test cố định trong `test_qlab.py`: `FakeKG` thay `kg()` có `clock()`; assert không xoá khi status không rõ, không vượt `MAX_GPU_PER_ACC`, lỗi code không retry, NO_GPU không tính retry; `release.py` chạy test này.

### HMM-OPS-72 — (HMM) Mọi tối ưu phải có test chứng minh kết quả không đổi, viết trước đợt
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L72; PDF2 §3.6 (`tests/_forward_ref.py`, `test_forward_bitwise.py` 2 304 cấu hình)
- **Cách làm:** Test tham chiếu bitwise trên 2 304 cấu hình trước khi dùng bản tối ưu.
- **Quy tắc:** qlab: MỘT PHẦN — cần test tham chiếu cho `token_nll` theo đoạn so với full log-softmax (A2), và GPTQ có cache so với không cache.

### HMM-OPS-75 — (HMM) Canary 1–2 ô trước đợt lớn, kèm known-answer cho script chấm
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L75; ISSUES A88
- **Cách làm:** Canary bắt 2 bug; phát hiện scorer in "GO 0/0" trên tập rỗng.
- **Quy tắc:** qlab: MỘT PHẦN (smoke) — thêm known-answer cho `analyze.py` trong `test_qlab.py`: dữ liệu giả có ΔPPL biết trước; tập rỗng phải bị từ chối.

### HMM-OPS-106 — (HMM) Tái dùng hạ tầng đã kiểm, không viết lại cho mỗi pilot
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L106; D38e
- **Cách làm:** Pilot mới đi qua hạ tầng chung đã kiểm.
- **Quy tắc:** qlab: mọi biến thể mới đi qua `jobs.py` và `release.py`, không viết kernel tay.

## Kế thừa từ HMM-Develop — phương pháp (1 mục)

### HMM-M-1G-9 — Canary + known-answer test cho scorer mỗi wave (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L48 (A88)
- **Cách làm:** HMM chạy canary/known-answer test cho scorer. Quant: MỘT PHẦN.
- **Quy tắc:** bf16 Qwen3-1.7B PPL wt2 phải bằng số tham chiếu (±0.01); gsm8k scorer chạy trên 5 đáp án chuẩn đã biết; mỗi wave mở đầu bằng canary.
