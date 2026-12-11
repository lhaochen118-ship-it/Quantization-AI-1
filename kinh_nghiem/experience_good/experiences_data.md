# Cách làm hay — Dữ liệu, dataset, cache, provenance, tái sử dụng

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 19 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (7 mục)

### CQ-1 — Dùng mirror model không gated, tải từ HF trong kernel có internet
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` "Code & dữ liệu" · 10/12/2026
- **Cách làm:** Model Qwen/Qwen3-0.6B, Qwen/Qwen3-1.7B, unsloth/Llama-3.2-1B (mirror không gated); kernel CPU tải model từ HF (internet bật).
- **Quy tắc:** Với model gated, dùng mirror không gated tương đương để kernel tải được không cần token HF.

### CQ-2 — Token hoá sẵn dữ liệu eval/calib thành dataset public dùng chung
- **Nguồn:** `experiments/direction_c/HANDOFF_C.md` "Code & dữ liệu"; `handoff/HANDOFF_WORK.md` §5 · 10/12/2026
- **Cách làm:** Dataset public `cq-ptq-tokens`: token WikiText-2 test, C4 calib 128×2048 seed 0, C4 val 256×2048 cho tokenizer Qwen3 và Llama-3 (`tokens_qwen3.npz`, `tokens_llama3.npz`) + `cq.py`. Mọi kernel dùng cùng token nên calib/eval đồng nhất.
- **Quy tắc:** Cố định và đóng gói dữ liệu calib/eval (kèm seed) một lần, dùng chung cho mọi job.

### HMMREF-L1 — Tái sử dụng feature bank trước khi trích xuất lại
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 1 · 27/11/2026
- **Cách làm:** Các dump nb15a–d (6 descriptor × Nordland/RobotCar/CMU) có sẵn trên Kaggle tiết kiệm ~6–8 GPU-giờ; tải về ~17 MB/s.
- **Quy tắc:** Trước khi trích xuất/tính lại, tìm artefact đã có trên Kaggle (output kernel, dataset) và tái dùng.

### HMMREF-L7 — Hàng đợi + registry JSONL; bảng/hình sinh tự động
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 7 · 27/11/2026
- **Cách làm:** Hàng đợi `research/run_queue.sh` + registry JSONL cho phép chạy song song an toàn; bảng/hình sinh tự động từ registry (`make_tables.py`, `make_figure*.py`).
- **Quy tắc:** Không gõ tay số liệu; mọi bảng/hình sinh từ registry.

### HMMREF-Q2 — Mọi số liệu phải có run_id; bảng sinh bằng script
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 2
- **Cách làm:** Mọi số liệu phải có run_id hoặc nguồn trích dẫn. Bảng được sinh bằng script, không gõ tay.
- **Quy tắc:** Từ chối đưa vào báo cáo con số không truy được run_id.
- Xem thêm: HMMREF-L7

### VQ-11 — Tên file trong cấu hình E2 phải khớp tên file thật trong dataset Kaggle
- **Nguồn:** `handoff/HANDOFF_WORK.md` §6 · 10/12/2026
- **Cách làm:** Trước khi build kernel E2 từ cấu hình (`base`, `test`, `learn`, `gt`), kiểm lại tên file thật trong dataset Kaggle. Định dạng vector: `.fbin` (int32 n, int32 d, rồi float32 row-major), GT `.npy` int32 top-100.
- **Quy tắc:** Đối chiếu tên file cấu hình với danh sách file dataset trước khi đẩy.
- Xem thêm: QL-A24

### VQ-15 — Kết quả/dataset tái dùng được thì đưa lên Kaggle dataset public
- **Nguồn:** `handoff/HANDOFF_WORK.md` §2 mục 3, §5; `handoff/HANDOFF_RESEARCH.md` §1 · 10/12/2026
- **Cách làm:** Dữ liệu đã xử lý (Yandex T2I 1M subset + GT, DBpedia OpenAI-1536 split + GT, token PTQ) được public trên tài khoản chính của chủ dự án (có tài khoản dự phòng) để mọi kernel và phiên sau dùng lại; MSMARCO 1M + GT dự kiến upload sau khi encode xong.
- **Quy tắc:** Sau khi dựng dữ liệu tốn công (encode, GT), upload thành dataset public có mô tả định dạng và split/seed.

## Kế thừa từ HMM-Develop — vận hành (7 mục)

### HMM-CORE-8 — (HMM) Thu kết quả an toàn
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 8
- **Cách làm:** Kiểm tải đủ, mỗi lần thử một thư mục, state nằm ở chỗ bền, ledger theo lần thử, mô hình chi phí học từ số đo.
- **Quy tắc:** Không đánh DONE trước khi xác minh output đã tải đủ vào thư mục riêng của lần thử.
- Xem thêm: HMM-GAP-6

### HMM-GAP-9 — (HMM→qlab) Định danh code + phần cứng/precision trong mỗi dòng kết quả
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 9 (L69, L23, L55); `README.md` bảng ưu tiên (2026-12-08)
- **Cách làm:** Mỗi dòng mang code SHA, GPU, precision để truy vết, không trộn bảng T4/RTX, tắt TF32 rõ ràng.
- **Quy tắc:** Ghi `PROV["release"]` + phần cứng + `allow_tf32` vào mỗi dòng. Trạng thái qlab (README 2026-12-08): **MỘT PHẦN** — PROV có device, dtype, fisher_ctx/scale.

### HMM-OPS-52 — (HMM) Kết quả ghi theo từng đơn vị; chạy bù chỉ làm phần thiếu
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L52; PDF2 §3.5
- **Cách làm:** W4b chạy bù 22 phút, 0 OOM; `make_pairs3.py` bỏ các cặp đã đo, dùng chunk mới.
- **Quy tắc:** qlab: GAP; xem HMM-OPS-54.

### HMM-OPS-54 — (HMM) Resume theo từng mục khi đẩy lại
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L54; `make_pairs3.py`; `kaggle/l4x4/worker.py`; ISSUES A98
- **Cách làm:** Kết quả theo đơn vị ghi tăng dần; lần chạy lại bỏ qua đơn vị đã có output.
- **Quy tắc:** qlab: GAP (đẩy lại sau A20 làm từ đầu) — khi đẩy lại job đã có `results/<id>/**/results.jsonl` một phần, thêm `CFG["skip_done"]` để `jobs.py` lọc `CFG[key]`, hoặc thêm `kernel_sources=[ref attempt trước]`.

### HMM-OPS-74 — (HMM) Chạy thử cục bộ không ghi vào registry/kết quả chung
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L74; PDF2 §6
- **Cách làm:** Redirect `ROOT`/`REG` sang thư mục tạm (mẫu `run_redirect`).
- **Quy tắc:** qlab: GAP nhỏ — smoke cục bộ đặt `QLAB_RESULTS=$(mktemp -d)`; `analyze.py` bỏ dòng có `PROV["platform"] != "kaggle"` trừ khi `--include-local`.

### HMM-OPS-84 — (HMM) Manifest theo job, kiểm rc từng job khi nhập
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L84; `kaggle/cpu/build_cpu.py` (`cpu_manifest.json`); ISSUES A93
- **Cách làm:** Mỗi job ghi rc, wall_min, peak_rss_gb, oom_suspect, mount_s, build_commit, code_sha.
- **Quy tắc:** qlab: MỘT PHẦN (`summary.json`, `worker_rc`) — thêm `per_variant: [{name, rc|skipped, wall_s, peak_vram_gb}]`.

### HMM-OPS-88 — (HMM) Thư mục kết quả theo lần thử; bản về sau bản thắng thì không nhập
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L88; `gpu_dispatch._download`
- **Cách làm:** Tải vào `.part_<slug>` rồi `os.replace`; marker `.gpu_dispatch.json`; bản về sau bản thắng bị xoá.
- **Quy tắc:** qlab: GAP (`download()` ghi đè `results/<id>/` cả khi ERROR) — đổi thành `results/<id>/a<attempt_total>_<status>/` + symlink/file `CURRENT` trỏ lần DONE.

## Kế thừa từ HMM-Develop — phương pháp (5 mục)

### HMM-M-1G-1 — Registry jsonl là nguồn sự thật duy nhất (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L40 (`research/registry/runs.jsonl`, `overlay.jsonl`, `current.jsonl`, `research/audit/current_view.py`)
- **Cách làm:** Mỗi run HMM có run_id, experiment_id, hypothesis_ids, dataset, seed, split, status, metrics, evidence_level, config_hash, code_sha, git_commit, remote_run_id, compute, artifacts, date_utc. Quant: MỘT PHẦN (`results/<job>/results.jsonl` + `results_tables.json`, thiếu code_sha/status/hypothesis_id).
- **Quy tắc:** Sinh `experiments/results/registry.jsonl` khi merge job, có `code_sha` (hash `qlab/*.py`), `config_hash`, `gpu`, `dtype`, `seed`, `status`.

### HMM-M-1G-2 — Overlay thay vì xoá; run lỗi giữ với status invalid/superseded (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L41
- **Cách làm:** HMM overlay {run_id, status_override, superseded_by, reason, issue}, liên kết ISSUES A##. Quant: THIẾU — `analyze.py` dòng 88–92 "tag đầu tiên thắng" ngầm loại trùng mà không ghi lý do.
- **Quy tắc:** Run gptq có act_order lỗi (trước C4) đánh `superseded`, lý do "C4/A-xx"; không xoá khỏi `results/`.

### HMM-M-1G-3 — Lưu sufficient statistics để tính lại mọi kiểm định (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L42 (A45 blockstats.npz)
- **Cách làm:** HMM lưu blockstats.npz. Quant: CÓ — đã lưu `nll_<tag>.pt` theo cửa sổ.
- **Quy tắc:** Lưu thêm id tài liệu/bài cho mỗi cửa sổ để làm cluster bootstrap (HMM-M-1D-1).

### HMM-M-1G-4 — Bảng sinh từ registry, không gõ tay (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L43 (`make_*.py`, `make_all_results.py`)
- **Cách làm:** HMM sinh mọi bảng bằng script. Quant: CÓ (`RESULTS_V10.md` tự sinh).
- **Quy tắc:** README/bảng paper cũng sinh từ `results_tables.json`.

### HMM-M-1G-5 — Kiểm hợp nhất (consolidation check) (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L44 (A53)
- **Cách làm:** HMM kiểm #rows = #jobs, so byte thư mục run, git_commit = commit lock. Quant: THIẾU.
- **Quy tắc:** Viết script kiểm: mọi job trong `make_plan.py` có results, không job thừa, commit chạy = commit protocol.
