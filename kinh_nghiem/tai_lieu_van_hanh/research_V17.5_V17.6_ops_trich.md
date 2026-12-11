# Trích phần VẬN HÀNH từ chương trình V17.5/V17.6 (repo cũ, nhánh `claude/adoring-knuth-kq9at3`)

> **[kinh_nghiem]** Chỉ giữ bài học vận hành/phương pháp từ `research/README.md`, `research/V17.5_CKVC/{DECISION_LOG,NEXT_ACTIONS}.md`, `research/V17.6_CellGuard/{DECISION_LOG,NEXT_ACTIONS}.md`. Phần kết quả khoa học (gate PASS/FAIL, số đo của CKVC/CellGuard) KHÔNG chuyển (clean-room; xem `../README.md`). Code dùng lại: `../code_tham_khao/research_ops/kq.py`, `../code_tham_khao/research_shared/lmio.py`. Lỗi vận hành của chương trình này: `QR-A01`–`QR-A04`, `QR-G01`, `QR-G02` trong `../experience_faults/`.

## 1. `research/README.md` (nguyên văn, đã ẩn danh)

> # research/ — chương trình song song V17.5 (CKVC) và V17.6 (CellGuard)
>
> Bắt đầu 11/12/2026 theo Research Master Prompt V17.5 & V17.6 (chủ dự án). Độc lập với V17 DARQ/CIR (branch `17`, Agent khác).
> Nguồn handoff: `../handoff/V17.5_V17.6_combined/` (SHA-256 manifest đã kiểm, khớp 100%).
>
> | Thư mục | Nội dung |
> |---|---|
> | `V17.5_CKVC/` | Track A — KV cache: Causal Key–Value Error Compensation. KB 14 file + `code/ckvc/` + `results/` |
> | `V17.6_CellGuard/` | Track B — W/A gauge geometry & calibration generalization. KB 14 file + `code/cellguard/` + `results/` |
> | `shared/lmio.py` | Hạ tầng dùng chung: tìm asset Kaggle, nạp model, lấy mẫu tài liệu C4/GSM8K/code |
> | `ops/kq.py` | Launcher Kaggle gọn: lấp 2 GPU + 5 CPU mỗi tài khoản theo thứ tự, gap 1,6 s, 429 backoff, phân loại lỗi, ẩn danh `kNN` |
> | `ops/state_anon.json` | Trạng thái job (ẩn danh), dùng để khôi phục khi container mất |
>
> Tách track: hai thư mục, hai plan (`code/plan_v175.json`, `code/plan_v176.json`), hai bộ KB/gate/decision log; cùng branch git
> `claude/adoring-knuth-kq9at3` (branch được cấp cho phiên này) để không đụng branch `17`.
>
> Quy tắc vận hành: `../CLAUDE.md`, `../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`, `../experience_faults/`. Token Kaggle/HF chỉ qua biến môi trường.
> Chạy: `QR_ACC="<token1> <token2> ..." QR_SHARED_DS=<owner/slug> python3 research/ops/kq.py loop research/*/code/plan_v17*.json`.

## 2. Quyết định có tính vận hành (nguyên văn từ DECISION_LOG)

| ID | Ngày (UTC) | Quyết định | Lý do / bằng chứng |
|---|---|---|---|
| D-175-01 | 11/12 09:10 | Base = `81a9ff28` (V16 snapshot, theo README handoff) merge vào branch phiên `claude/adoring-knuth-kq9at3`; code ở `research/V17.5_CKVC/`, không sửa `experiments/qlab` của V16/V17 | Handoff yêu cầu branch riêng từ 81a9ff28; harness chỉ cho push branch phiên; tách thư mục tránh xung đột với branch `17` |
| D-175-02 | 11/12 09:12 | Gộp E00–E03 vào **một job/(model, seed)** dùng chung một lượt trace; E00 là bản 2 tài liệu của cùng code, chạy trước, job w1 phụ thuộc E00 | T2 (không lặp pha chung); E01/E02/E03 cùng traces. Số job vật lý giảm (12 thay vì 36) nhưng mọi arm/đối chứng giữ nguyên |
| D-175-05 | 11/12 10:45 | Huỷ 7 job CPU kẹt QUEUED > 1,5 h trên tài khoản RTX, chuyển sang tài khoản T4-only (t01): 1.7B chạy T4 fp32 CUDA, còn lại CPU | QR-A01 |
| D-176-01 | 11/12 09:12 | Code ở `research/V17.6_CellGuard/code/cellguard/` (không sửa qlab.py); branch phiên chung với V17.5 nhưng thư mục, plan, KB, gate riêng | Handoff: module riêng, không đụng V17/V17.5 |
| D-176-02 | 11/12 09:18 | E00 + E01 gộp một job/(model, seed); E00 bản rút gọn (2 layer, fit ≤ 2048) chạy trước | T2; E00 kiểm fold FP32 trên model thật trước E01 |
| D-176-06 | 11/12 10:50 | Như D-175-05: chuyển sang t01 (T4 cho 1.7B, CPU cho phần còn lại) | QR-A01 |

## 3. Bài học rút ra (diễn giải lại, không kèm số liệu khoa học)

- **Tách track trên cùng branch:** hai chương trình song song dùng hai thư mục, hai plan, hai bộ KB/gate/decision log riêng; module mới không sửa code của track khác (D-175-01, D-176-01). Branch phiên do harness cấp là branch duy nhất được push.
- **Gộp thí nghiệm có chung bước đắt vào một job/(model, seed):** E00–E03 dùng chung một lượt trace; bản E00 là bản thu nhỏ của cùng code chạy trước, job wave 1 phụ thuộc E00 → số job vật lý giảm 3× mà mọi arm/đối chứng giữ nguyên (D-175-02, D-176-02; T2).
- **Mở wave theo gate, ghi rõ trạng thái gate trước khi mở hoặc kill** (D-175-07, D-176-09): wave 2 chỉ mở khi các gate yêu cầu đạt; không kill job khi gate chưa đủ dữ liệu; quyết lại ngay khi có kết quả wave 1 (khớp T10).
- **Tiền đăng ký trước khi thấy dữ liệu LLM** (D-175-04, D-176-03): khoá tham số, proxy chính, vùng eval; oracle chỉ là diagnostic. Lệch kế hoạch vì giới hạn tài nguyên phải ghi là *deviation* (D-176-03 ghi rõ fit size đổi vì giới hạn CPU).
- **Ngưỡng kiểm số học phải tính tới round-trip dtype** (D-176-11): kiểm tra bất biến FP32 trượt ngưỡng ở model ≥ 4B vì round-trip fp32 của trọng số, không phải lỗi thuật toán → ghi deviation, nới ngưỡng có lý do hoặc kiểm bằng fp64 trên 1 layer; báo cáo minh bạch.
- **Tách non-determinism của kernel khỏi lỗi code** (V17.5 NEXT_ACTIONS): so một lượt với chia đoạn bằng fp64 trên GPU (1 tài liệu), ghi mean |Δ| chứ không chỉ max.
- **Ghi GPU/CPU-h vào ledger sau mỗi job** (V17.5 NEXT_ACTIONS 1; file `GPU_RESOURCE_LEDGER.csv` mỗi track).
- **Probe RTX trước khi dời model lớn sang RTX; asset phải offline** (V17.5 NEXT_ACTIONS 5; QR-A01, QR-A03).
- **Job bị huỷ/đổi làn phải để lại ghi chú trong state** (`note: "QR-A01: CPU QUEUED >1.5h on RTX account, cancelled+rerouted"` trong `research/ops/state_anon.json`) để container mới khôi phục và hiểu vì sao.
