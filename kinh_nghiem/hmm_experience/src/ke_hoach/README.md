# ke_hoach — kế hoạch phát triển

Thư mục chứa **bản kế hoạch phát triển hiện hành** và các bản kế hoạch sau này. Mỗi lần có bản mới: bản cũ chuyển vào `luu_tru/`, không xoá.

| File | Nội dung |
|---|---|
| `KE_HOACH_PHAT_TRIEN_V3.pdf` (+ `.md`) | **Bản hiện hành (01/12/2026).** Hợp nhất Roadmap V2 với 8 pilot trên dữ liệu thật (P1–P8), xếp hạng lại các phương án, thêm phương án mới S–Y, chương trình W6–W9 |
| `KE_HOACH_TRIEN_KHAI_W6_W9.md` | **Kế hoạch triển khai (01/12/2026):** chạy gì, ở đâu, bao nhiêu phiên CPU/GPU, tài khoản nào, cổng kiểm tra trước khi chạy, lịch W6a/W6b/G1, W7–W9 |
| `luu_tru/HMM_Core_Localization_Research_Roadmap_V2.pdf` | Roadmap V2 gốc (khung chat khác, 01/12/2026) |
| `luu_tru/hmm_selective_pilots.py`, `luu_tru/hmm_selective_pilots_results.txt` | Tệp đính kèm của V2: hai pilot tổng hợp |

Code và kết quả của pilot V3 nằm ở nhánh `hmm-core-localization`:
- `research/pilots/v3_pilots.py`;
- `research/pilots/out/`;
- `research/reports/PILOTS_V3.md`.

Tên thư mục viết không dấu (`ke_hoach`) để tránh lỗi đường dẫn có dấu cách và dấu tiếng Việt trong shell và trên Kaggle.
