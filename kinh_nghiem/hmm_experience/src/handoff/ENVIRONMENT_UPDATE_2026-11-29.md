# Cập nhật môi trường và quy trình — phiên bản 2026-11-29

*Theo Operations Plan v1.3 §7.2: "Research Workflow.pdf / environment_summary.pdf — cập nhật theo thực tế nếu là tài liệu còn được sử dụng; ghi version/ngày và hạn chế".*

*Tài liệu gốc `hmm_datasets_environment_summary(1).pdf` (DIVE-HMM / H-Navi) và `Research Workflow (1).pdf` được giữ nguyên ở gốc repo. File này ghi những gì **khác** với chúng trong dự án HMM-Core Localization.*

## 1. Môi trường chạy thực tế (khác với environment_summary gốc)

| Mục | Tài liệu gốc | Thực tế dự án HMM-Core (27–29/11/2026) |
|---|---|---|
| GPU | NVIDIA RTX PRO 6000 Blackwell (~96 GB VRAM) | **Kaggle L4 x4** (4 × L4, ~22 GB mỗi GPU, 48 vCPU, 189 GB RAM; python 3.13.16, torch 2.11.0+cu130, CUDA 13.0 — đo từ log k11 [V]); **Kaggle T4** cho việc một tiến trình |
| CPU | — | **Kaggle CPU commit session** (4 vCPU, ~30 GB RAM, không internet), mọi tài khoản đã cấp theo D16. Container điều phối 4 vCPU, ~16 GB (python 3.13, numpy 2.5.3, scipy 1.18.1) |
| Dữ liệu chạy HMM | Ảnh thô + bundle | **Feature bank** (descriptor fp16) trên các dataset Kaggle public của acc21 (`hmm-featbank-v4` v2, `vpr-descriptor-dumps`, `hmm-featbank-extra`, `hmm-seqvlad-frames`, `*-vpr-dump`). Ảnh thô chỉ cần cho GPU |
| Dataset dùng | 4Seasons, Extended CMU (+2), RobotCar Seasons v2, Nordland Full/Short | Các bộ đó **cộng thêm**: MSLS (cph, sf), Oxford RobotCar, Boreas, NCLT, St Lucia, Brisbane-Event-VPR, QUT Gardens Point / SouthBank, KITTI. Danh mục và giấy phép: `research/DATASETS.md` |
| Offline / internet | Bundle offline, `PIP_NO_INDEX=1` | Giữ nguyên (kernel không internet; trừ kernel JIST được người dùng duyệt, D11) |
| Đầu ra | `/kaggle/working/dive_hmm` | `/kaggle/working` (runner L4x4, runner CPU); kết quả merge vào `research/registry/runs.jsonl` |

**Hạn chế:**

- Hạn mức GPU (30 GPU-giờ/tuần/tài khoản) là [R], chưa đọc được qua API.
- Giới hạn thời gian phiên CPU (khoảng 12 giờ) chưa kiểm.
- Nordland Short không dùng trong dự án này.

## 2. Quy trình (Research Workflow) — đang ở đâu

| Phase (Research Workflow) | Trạng thái | Tài liệu |
|---|---|---|
| 1 Literature và research gap | Có (`LITERATURE.md`, `NOVELTY.md`); kiểm toán tính mới của M2/ME chưa đủ | `research/NOVELTY.md` |
| 2 Novel idea | IA-HMM: LLR có null chính xác, trọng số AR(1), emission vận tốc từ thay đổi ngoại hình, hình học như emission | `research/THEORY.md`, `MASTER_PLAN.md` |
| 3 Phương pháp hoàn chỉnh | Xong | `hmmloc/` |
| 4 Dataset và môi trường | Xong (15 dataset, feature bank public) | `research/DATASETS.md` |
| 5 Implementation và debugging | Xong; test G0 vét cạn | `tests/` |
| 8 Evaluation / 9 Ablation / 10 Full experiment | Phần lớn xong (509 run); còn bộ chọn v2, H2/H5/H6b, hình học mở rộng | `handoff/PDF1_Scientific_Findings.md` |
| Viết bài | Chưa (Ops Plan §9: chỉ khi gate phù hợp và người dùng duyệt) | — |

**Version:** 2026-11-29, commit ghi ở `READ_ME_FIRST.md`.
