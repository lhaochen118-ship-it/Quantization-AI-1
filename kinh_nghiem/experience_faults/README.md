# experience_faults/ — Lỗi đã mắc — để không lặp lại

Mỗi mục là một lỗi đã xảy ra thật, kèm nguyên nhân, chi phí và quy tắc phòng tránh. Thư mục anh em: [`../experience_good/`](../experience_good/README.md).

> **Bản gộp (11/12/2026, chuyển sang Quantization-AI-1):** hợp mọi mục `### <ID>` của các nhánh repo cũ `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f` (= `claude/robust-fisher-seqnorm-allocation`), `gpu-tier-quant` (`origin/main` không có thư mục này). Tổng **236 mục** (thêm NEW-20261212-Q6…Q11 ngày 12/12/2026, NEW-20261213-Q12…Q19 và R1…R5 ngày 13/12/2026). Mục có ở một số nhánh ghi "_Có ở nhánh: …_"; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm ghi "Bổ sung (nhánh X)". Mục V15–V17 mà nhánh cũ đặt cuối nhóm HMM được gom vào nhóm "Dự án Quantization-AI — mục bổ sung V15–V17" ở cuối file. Tên tài khoản thật đã ẩn danh `accNN`.
> Đường dẫn trong dòng **Nguồn** trỏ về repo CŨ (`Quantization-AI-`), không phải repo mới; các file `positive_findings/`, `negative_findings/`, `experiments/results/` KHÔNG được chuyển (clean-room, xem `../README.md`).

## File theo chủ đề
| File | Chủ đề | Số mục |
|---|---|---:|
| [`experiences_code.md`](experiences_code.md) | viết code, test, số học fp16/overflow, bug logic | 29 |
| [`experiences_GPU.md`](experiences_GPU.md) | tầng RTX/L4/T4, VRAM/OOM, dtype, multi-GPU, kernel CUDA/Triton | 24 |
| [`experiences_CPU.md`](experiences_CPU.md) | phiên CPU Kaggle, song song tiến trình, RAM host, CPU container Claude | 14 |
| [`experiences_accounts.md`](experiences_accounts.md) | chia tài khoản, quota, quyền cuộc thi, quy tắc theo tài khoản, ẩn danh, token | 10 |
| [`experiences_threads.md`](experiences_threads.md) | chia luồng/chia việc: điều phối job, lập lịch, retry, watchdog, nhiều agent/khung chat | 18 |
| [`experiences_kaggle_platform.md`](experiences_kaggle_platform.md) | metadata kernel, API/CLI, rate limit, logs/output, dataset, offline | 61 |
| [`experiences_data.md`](experiences_data.md) | dữ liệu, dataset, cache, provenance, định dạng file | 21 |
| [`experiences_research_method.md`](experiences_research_method.md) | protocol, preregistration, thống kê, baseline, novelty, viết paper | 37 |
| [`experiences_process.md`](experiences_process.md) | bàn giao, tài liệu, giao tiếp với chủ dự án, git, vận hành phiên Claude | 21 |

Mỗi mục chỉ nằm ở **một** file (chủ đề chính nhất); liên quan thì ghi "Xem thêm: <ID>". Trong mỗi file, mục được nhóm theo nguồn: dự án này trước, kế thừa HMM-Develop sau.

## Cách tra
`grep -rn "<ID>" .` hoặc `grep -rni "<từ khoá>" .` — không đọc cả file.

## Cách thêm mục mới (bắt buộc khi gặp lỗi mới / cách hay mới)
Thêm vào cuối nhóm "Dự án Quantization-AI" của file chủ đề, cập nhật dòng "Tổng" ở đầu file:
```
### NEW-<yyyymmdd>-<n> — <tiêu đề ngắn>
- **Nguồn:** `<file>` § · <ngày>
- **Chuyện gì xảy ra:** … (số liệu, chi phí GPU-h/phút)
- **Nguyên nhân:** …
- **Quy tắc:** … (mệnh lệnh, áp dụng ngay)
```

## Tiền tố ID
| Tiền tố | Nguồn gốc |
|---|---|---:|
| `QL-A*`, `QL-B*`, `QL-C*`, `QL-CHK-*` | `experiments/qlab_docs/LESSONS_LEARNED.md` cũ (A1–A48, B1–B13, bài học khoa học, checklist). Code ghi "LESSONS A44" = `QL-A44` |
| `HMMREF-*` | `sources/hmm_develop/hmm_ref/docs/` (ENGINEERING_LESSONS R1–R21, quy tắc hạ tầng) |
| `VQ-*`, `CQ-*` | `handoff/HANDOFF_WORK.md`, `handoff/HANDOFF_RESEARCH.md`, `experiments/direction_c/HANDOFF_C.md` (hướng B/C) | **Các file nguồn này đã gỡ khỏi repo (10/12, hướng chỉ CPU tách sang khung chat khác); xem lịch sử git, nhánh `claude/clever-gauss-lbmp49`.**
| `HMM-OPS-*`, `HMM-GAP-*`, `HMM-CORE-*` | `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md`, `README.md` (dự án HMM-Develop) |
| `HMM-M-*`, `HMM-MGAP-*` | `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` |
| `QR-A*`, `QR-G*` | Vận hành chương trình V17.5/V17.6 (`research/ops/kq.py`), nhánh `claude/adoring-knuth-kq9at3` (11/12/2026) |
| `QL-G-V16-*` | Cách làm hay V16 (nhánh `17`/`claude/focused-sagan-wln53f`) |
| `NEW-<ngày>-<n>` | Mục mới thêm sau 10/12/2026 (vd `NEW-20261211-1`) |
