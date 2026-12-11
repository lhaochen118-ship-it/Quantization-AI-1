# 06 — Vấn đề còn mở và đề xuất kế hoạch tiếp theo (để khung chat sau lên kế hoạch)

## A. Vấn đề còn mở (cần xử lý hoặc ghi rõ)

| ID | Vấn đề | Mức độ | Việc cần làm | Chi phí |
|---|---|---|---|---|
| O1 | msls-cph DINOv2 / MixVPR và nclt DINOv2 vẫn là run cũ, chưa có leak/fallback (OURS_devselected; msls-cph DINOv2 0.336 < single 0.400) | **cao**: ô thua ảnh đơn duy nhất ngoài KITTI | chạy lại `e07_motionev` với code hiện tại (3 job, Kaggle CPU) | khoảng 1 giờ CPU (MSLS nặng: 1 job mỗi phiên, R15) |
| O2 | IMM+ME (E18c) mới chạy ở 9 ô, chưa nằm trong bộ chọn OURS | cao (cơ hội) | thêm IMM+ME vào ứng viên của `e07_motionev`, chạy lại toàn bộ E18 (giống làn sóng A32) | khoảng 130 ô × 5–30 phút CPU; 14 tài khoản × 5 phiên |
| O3 | Bộ chọn theo NLL calibration có thể bỏ lợi ích R@1 (N8); 1 traversal calibration không đủ (4s3) | cao | thử cross-fitting hoặc BMA (05 §4); khoá giao thức **trước** khi nhìn test (ghi vào PROTOCOL v2) | CPU, vài giờ |
| O4 | Bộ trích xuất đa GPU `task_extract.py` chưa chạy trên GPU. Dò batch tự động, kiểm tra precision, chia đôi khi OOM và đọc trước trọng số đã cài và test CPU ngày 29/11 | trung bình | smoke L4 theo hướng dẫn L4x4 §13.6 và §13.9 (khoảng 0.3–0.5 GPU-giờ), ghi bảng đo vào §11 | GPU 5 tài khoản |
| O5 | ~~Feature bank `*_nat`, `hmm-k13-newds`, `hmm-k14-kitti` chỉ có trong container cũ~~ | **ĐÃ XONG 29/11** | dataset public `acc21/hmm-featbank-v4` (1.8 GB, 225 file, đã kiểm đủ) | — |
| O6 | A20 (geometry và retrieval đếm hai lần) | thấp | chỉ cần khi kết hợp I30 với M5 trong cùng posterior | — |
| O7 | A24 (ORACLE_motion NaN trên nordseg1-tw) | thấp | guard zero-mass trong `forward_kernel_seq` | CPU, ít |
| O8 | H2, H5, H6b, H9, H10, H19 chưa kiểm; H13 đạt (E21) nhưng chưa ghi vào HYPOTHESES | trung bình | phân tích trên registry (H2: hồi quy bậc hai trên 126 ô; H5/H6b: ρ̂ từ chuỗi LLR calibration) | CPU, ít |
| O9 | CaseVPR (learned-sequence) chưa chạy | trung bình | tìm trọng số chính thức; cần kernel có internet (người dùng phải duyệt như JIST, D11) | GPU |
| O10 | Thống kê theo họ giả thuyết / theo dataset thay vì theo ô (03 §B.4) | trung bình | mở rộng `stats_holm.py`: mixed-effects, hoặc bootstrap theo dataset | CPU |
| O11 | KITTI, MSLS: giới hạn (N6, N7) | — | ghi là giới hạn; tuỳ chọn null với lưới exit rộng hơn + map từ traversal riêng | CPU |
| O12 | ~~`research/reports_tmp_tables.md` là file nháp cũ~~ | **ĐÃ XONG 29/11** | chuyển vào `research/archive/` (Ops Plan §7.1) | — |
| O13 | Bộ điều phối mới (`research/sched/orchestrate.py`, KaggleBackend) **chưa chạy với Kaggle thật**; chi phí khởi động phiên (3 phút), độ trễ push (8 s) và RAM mỗi job là ước lượng | **cao** | đợt đầu **nhỏ** (ví dụ O1: 3 ô, 1 tài khoản), đọc `cpu_manifest.json` / `observed.jsonl`, rồi mới chạy đợt lớn | ít |
| O14 | 195 run Kaggle cũ mang `git_commit = nogit` (A36) | thấp | không khôi phục được chính xác; ghi rõ khi trích dẫn | — |

## B. Đề xuất kế hoạch (Claude xếp theo giá trị khoa học trên chi phí)

**Giai đoạn 8a — Làm sạch và khoá giao thức (CPU, 1 phiên)**

1. O1: chạy lại 3 ô cũ.
2. O8: phân tích H2 / H5 / H6b từ registry (không chạy HMM mới).
3. O3: thiết kế và **khoá** PROTOCOL v2 cho bộ chọn (cross-fit hoặc BMA).
   - Pre-register: tiêu chí, lưới, ứng viên gồm IMM+ME, fallback.
   - Ghi DECISIONS D15 **trước** khi chạy test.

**Giai đoạn 8b — Làn sóng E18 v2 (Kaggle CPU, theo D16: ít tài khoản nhất, ưu tiên acc21 → acc30 → …)**

4. O2 + O3: chạy lại mọi ô E18 và E37 với bộ chọn v2.
   - `research/sched/plan.py registry:E18,E37` → `research/sched/orchestrate.py` (CHIEN_LUOC_CHIA_VIEC.md C-1). Mô phỏng: 4 tài khoản, 39 phiên, khoảng 65 phút. **Không** dùng `dispatch_e18_wave.py` (cũ).
   - Merge bằng `merge_remote_runs.py`.
   - Bảng tự sinh lại: `make_newds_table.py`, `make_offline_table.py`, `make_native_table.py`, `handoff_v4/make_all_results.py`.
   - Tiêu chí thành công đặt trước:
     - không ô nào dưới ảnh đơn quá 0.005;
     - số ô thua SeqSLAM causal giảm so với 18/126.

**Giai đoạn 8c — Hình học khắp nơi (GPU L4x4 + CPU)**

5. Nối tiếp O4: smoke `task_extract`, rồi k09 (LightGlue + MAGSAC) cho 4Seasons, Oxford, MSLS-cph trong 1–2 phiên L4x4. Tiếp theo E34 (I30) trên các dataset này.
6. M5 trên Oxford / MSLS nếu có pose (6DoF).

**Giai đoạn 8d — Open-world và độ phân giải vị trí (CPU)**

7. Null state với lưới exit rộng hơn (R11) trên NCLT và Oxford (có đoạn off-map thật); báo AUROC, FPR@95, thời gian bắt lại.
8. Node con hoặc nội suy vị trí trong HMM để giảm near-miss (T4.1).

**Giai đoạn 9 — Viết**

9. Report v2 / paper:
   - bảng chính theo bản đồ chế độ (05 §2);
   - online và offline tách riêng;
   - lý thuyết T1 kèm dose-response;
   - hình học lan truyền; 6DoF;
   - giới hạn (03).

## C. Quyết định cần người dùng

- Có chạy làn sóng E18 v2 (O2/O3) không? Theo mô phỏng: khoảng 39.5 giờ-lõi CPU, 4 tài khoản, khoảng 65 phút wall.
- GPU: chỉ 5 tài khoản (D13). Có chạy smoke L4 cho `task_extract` và k09 mở rộng không?
- CaseVPR: có cho kernel bật internet để tải trọng số không?
- Venue và claim chính: VPR có xác suất, hay hệ robotics 6DoF (05 §7)?
