# Hợp đồng code của 3 hướng (CDQ / AKV / REQ) với bộ điều phối `ops/qtri.py`

Bản 1 — 11/12/2026. Bộ điều phối chỉ biết các file/hàm dưới đây. Sai hợp đồng = job không chạy được.

## 1. Cây thư mục mỗi hướng (`<t>` ∈ `cdq`, `akv`, `req`)
```
tracks/<t>/code/run.py        entry duy nhất của mọi job (Kaggle hoặc local)
tracks/<t>/code/jobs.py       def jobs(sel: dict) -> list[dict]   (danh sách shard của mọi node có code)
tracks/<t>/code/gates.py      python gates.py <NODE> <results_root>  -> in 1 dòng JSON cuối cùng
tracks/<t>/code/tests/        pytest, chạy CPU, model ngẫu nhiên tí hon, KHÔNG tải mạng, < 3 phút
tracks/<t>/code/<pkg>/        code thuật toán riêng của hướng (KHÔNG import code hướng khác)
tracks/<t>/state/PREREG.md    ngưỡng gate đăng ký TRƯỚC khi có kết quả (threshold_version)
tracks/<t>/state/selections.json   lựa chọn đã khoá (vd λD từ E05) — gates.py ghi, jobs.py đọc
tracks/<t>/results/<job_id>/  bộ điều phối tải output Kaggle về đây (giữ nguyên cấu trúc /kaggle/working)
```
Hạ tầng dùng chung DUY NHẤT: `tracks/shared/lmio.py` (tìm asset, nạp model, đọc dữ liệu, sha256, meta). Không có
thuật toán trong `shared/`. Clean-room: mỗi hướng không đọc/import code, kết quả của hướng khác hay repo cũ.

## 2. `jobs.py`
`jobs(sel)` trả list dict, mỗi dict là một shard chạy được ngay khi node đủ điều kiện (`sel` = nội dung
`selections.json`, để shard sau dùng lựa chọn đã khoá). Trường:
| khoá | nghĩa |
|---|---|
| `id` | duy nhất, chữ thường/số/`-`, ≤ 40 ký tự, có tiền tố hướng: `cdq-e02-m0` |
| `node` | ID node trong `job_graph.csv` (vd `E02`, `K03_Q`, `R02_O`) |
| `kind` | `gpu` (RTX PRO 6000 96 GB, không internet) · `cpu` (Kaggle CPU 4 vCPU/32 GB, có internet) · `local` (container điều phối, ≤ 5 phút CPU, dùng cho E01/K01/R01) |
| `cfg` | dict JSON truyền cho `run.py` (phải có `node`); bộ điều phối thêm `out` |
| `assets` | tên kernel tài sản cần gắn: `qtri-asset-data`, `qtri-asset-qwen-small`, `qtri-asset-olmoe`, `qtri-asset-llama32-3b`, `qtri-asset-qmoe-p0`, `qtri-asset-qmoe-p1` |
| `est_h` | ước lượng giờ chạy (đo thật sẽ thay) — phải < 11 (giới hạn phiên 12 h) |
| `needs` | (tuỳ chọn) list `sel` key phải có trước khi chạy (vd `["E05.lambda_D"]`) |
Một node xong khi MỌI shard của nó DONE; khi đó bộ điều phối gọi `gates.py <NODE>`. Chia shard theo seed/model/arm
độc lập để chạy song song (mỗi tài khoản 2 GPU); không Cartesian sweep.

## 3. `run.py`
`python run.py '<cfg json>'`. Ghi mọi thứ vào `cfg["out"]` (Kaggle: `/kaggle/working/out`).
- Ghi kết quả từng phần ngay khi có (`*.jsonl` append + flush): phiên Kaggle bị cắt ở 12 h không để lại gì khác.
- In `QTRI_PROGRESS <phase> <x/y> <elapsed_s>` định kỳ; in thời gian nạp model riêng (QL-A40).
- Kết thúc thành công: ghi `out/meta.json` CUỐI CÙNG: `{"status":"DONE","node","job_id","cfg","env":lmio.env_info(),
  "timings":{...},"peak_vram_gb","artifacts":{file: sha256},"code_sha"}` (dùng `lmio.write_meta`).
- Lỗi: in `QTRI_JOB_FAILED <lý do>` + traceback, exit ≠ 0 (bộ điều phối phân loại CODE, không đẩy lại mù).
- Hết VRAM: bắt `torch.cuda.OutOfMemoryError` → in `QTRI_OOM`; giảm batch như nhau cho mọi arm chỉ khi protocol cho phép.
- Không internet trên GPU: chỉ dùng `lmio.find_model()/find_data()`; asset thiếu → `QTRI_JOB_FAILED missing asset`.
- Không `pip install` trên GPU (không mạng). Image Kaggle: Python 3.13, torch + transformers + numpy/pandas/scipy/pyarrow có sẵn.
- Dữ liệu: dùng split theo hash tài liệu (fit/dev/mechanism-holdout/test tách rời, ghi hash vào output). KHÔNG đụng final test trước FREEZE.
- Output gọn (< 2 GB, tốt nhất < 200 MB); không ghi lại trọng số model.
- Phép `torch.linalg` dạng batch nhỏ: giải trên CPU fp64 (QR-G01). Logits [T, vocab] tính theo khối, không giữ fp32 toàn bộ (QR-G02).
- Tôn trọng `cfg.get("smoke")`: nếu True chạy kích thước tí hon (dùng trong test local).

## 4. `gates.py`
`python gates.py <NODE> <results_root>` đọc `results_root/<job_id>/out/*` của mọi shard thuộc node, so với ngưỡng trong
`state/PREREG.md`, in một dòng JSON cuối: `{"node","status": "PASS"|"FAIL"|"BLOCKED"|"NEEDS_REVIEW",
"evidence": {... theo handoff_v3.1/gate_evidence_schema.json ...}, "selections": {...tuỳ chọn...}}` và ghi
`state/evidence/<NODE>.json`. Node `kind=experiment/diagnostic`: PASS = tiêu chí release của node đạt (diagnostic PASS = đo hợp lệ).
Node `gate` (CG_Q, KG_Q, RG_O, CN, K08, R03N …): `NEEDS_REVIEW` kèm tóm tắt bằng chứng — agent điều phối duyệt.
Không bao giờ tự nới ngưỡng. FAIL ghi lý do đo được; BLOCKED = thiếu input/hạ tầng.

## 5. Tài sản offline (đường dẫn tương đối dùng với `lmio`)
Model: `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-1.5B`,
`allenai/OLMoE-1B-7B-0924`, `unsloth/Llama-3.2-3B-Instruct`, `unsloth/Llama-3.2-3B` (Llama/Qwen-MoE: dùng sau, Type 2),
`Qwen/Qwen1.5-MoE-A2.7B` (2 phần, `lmio.find_model` tự ghép).
Dữ liệu (`lmio.find_data("<repo>/<file>")`, .gz đã giải nén): `allenai/c4/en/c4-train.0000{0,1}-of-01024.json`,
`allenai/c4/en/c4-validation.0000{0,1}-of-00008.json`, `Salesforce/wikitext/wikitext-2-raw-v1/{train,validation,test}-00000-of-00001.parquet`,
`allenai/ai2_arc/ARC-{Easy,Challenge}/{validation,test}-00000-of-00001.parquet`, `Rowan/hellaswag/data/validation-00000-of-00001.parquet`,
`baber/piqa/piqa_validation.parquet`, `allenai/winogrande/winogrande_xl/validation-00000-of-00001.parquet`,
`EleutherAI/lambada_openai/default/test/default.parquet`, `openai/gsm8k/main/{train,test}-00000-of-00001.parquet`,
`cais/mmlu/all/{validation,dev,test}-00000-of-00001.parquet`, `codeparrot/codeparrot-clean-valid/file-000000000001.json`,
`wikimedia/wikipedia/20231101.{vi,de}/train-00000-of-0000N.parquet` (mục `required:false` có thể thiếu → kiểm `None`).
Không có lm-eval-harness, auto-gptq, awq: baseline RTN/GPTQ/AWQ/KIVI tự cài trong từng hướng, ghi rõ "reimplementation".

## 6. Giờ máy
RTX PRO 6000 Blackwell 96 GB (sm_120), 1 GPU/phiên, ≤ 12 h. Khởi động phiên ~5–15 phút → gói nhiều arm cùng model vào một
shard (nạp model 1 lần, QL-A40/QL-B7), nhưng shard ≤ ~4 h để song song hoá. Cache artefact dùng chung (trace, Fisher, GPTQ init)
trong cùng shard; không tính lại giữa arm.

## 7. Dùng output của job trước (tuỳ chọn)
`"inputs_from": ["<job_id>", ...]` trong dict job: bộ điều phối đẩy job lên CÙNG tài khoản với job nguồn và gắn output
của nó (`kernel_sources`, private chỉ gắn được trong cùng tài khoản). Trong `run.py`: `lmio.find_prev("<job_id>")`
trả thư mục `out/` của job nguồn (None nếu không có → tự tính lại). Chỉ dùng khi tính lại tốn > 30 phút GPU.

## 8. Release snapshot (bắt buộc đọc)
Bộ điều phối KHÔNG chạy code đang sửa: `python3 ops/qtri.py release <TRACK>` chạy pytest rồi chụp `tracks/<t>/code` + `tracks/shared`
vào `ops/releases/<t>/`. `jobs.py`, `run.py`, `gates.py` được chạy TỪ SNAPSHOT. Vì vậy:
- `gates.py` phải tìm thư mục state bằng `os.environ.get("QTRI_TRACK_ROOT")` (bộ điều phối đặt = `tracks/<t>`), mặc định
  `dirname(dirname(abspath(__file__)))` khi chạy tay. Ghi `state/evidence/`, `state/selections.json` vào đó.
- `jobs.py` không đọc file ngoài code dir (selections được truyền qua tham số `sel`).
- Không import theo đường dẫn tuyệt đối tới `tracks/<t>/code`.

## 9. T4 (tài khoản chỉ có T4 ×2)
Job đặt `"t4_ok": true` được ưu tiên giao cho tài khoản chỉ có T4 (16 GB/GPU, KHÔNG có bf16 → fp16/fp32, có internet).
Chỉ gắn `t4_ok` khi: đỉnh VRAM < 14 GB (tính cả logits [T, vocab]), chạy đúng ở fp16/fp32, < 12 h, và không cần so sánh
cùng dtype với ô chạy trên RTX (QL-A22/A28/A53, QR-G02). `run.py` phải đọc dtype từ `torch.cuda.is_bf16_supported()`.
`"no_t4": true` luôn thắng.
