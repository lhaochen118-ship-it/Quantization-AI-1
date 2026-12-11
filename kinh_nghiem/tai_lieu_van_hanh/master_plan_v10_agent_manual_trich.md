# Trích phần QUY TRÌNH từ "Sổ tay thực thi cho AI agent" (Master Plan V10, repo cũ)

> **[kinh_nghiem]** Trích nguyên văn từ `docs/master_plan_v10/09_agent_manual.md` (nhánh `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f`; blob `0f64b04`): IX.2 quy tắc bất biến, IX.5 quy trình chạy, IX.6 luật quyết định, IX.7 cập nhật kho tri thức, IX.8 mẫu bàn giao, các dòng chung của IX.10. Bỏ IX.1, IX.3, IX.4, IX.9 và phần riêng của IX.10 (lịch thí nghiệm, module của phương pháp cũ — clean-room). Lưu ý: `QLAB_QUEUE_TIMEOUT` (900 s) ở IX.5 là giá trị cũ; quy tắc hiện hành: 35 phút cho RTX (`../quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` mục 0).

## IX.2 Quy tắc bất biến

- **R1. Không ghi đè dữ liệu lịch sử.** Mọi kết quả mới vào `results/v15-*`. Mọi tài liệu mới có phiên bản.
- **R2. Khoá protocol trước khi chạy** (commit + timestamp). Chạy xong mới viết RESULTS, và RESULTS được sinh bởi script `analyze_v15.py`, không sửa tay.
- **R3. Ghi mọi kết quả**, kể cả null và âm, vào `negative_findings/` hoặc `positive_findings/`, có mã ID mới (TQ-V15-…).
- **R4. Không claim tốc độ** nếu không có kernel thật đo được.
- **R5. Không thay mô hình, dữ liệu hay baseline âm thầm.** Thiếu thì ghi BLOCKED.
- **R6. Không mở PR, không merge nhánh, không xoá file** khi chưa có phê duyệt của chủ dự án.
- **R7. Repo public.** Không đưa dữ liệu nhạy cảm hay thông tin tài khoản vào repo. Tên tài khoản Kaggle chỉ nằm trong file ngoài repo (`QLAB_ACCOUNTS`).
- **R8. Kiểm tra "quá tốt"** trước khi ghi một kết quả dương lớn.

## IX.5 Quy trình chạy (nhắc lại từ README của nhánh GPU)

```bash
# 1) đóng băng release đã test
python experiments/qlab/release.py
# 2) dựng kernel/job
python experiments/qlab/build_jobs.py --plan experiments/qlab/plan_v15.json
# 3) điều phối (tài khoản ở file NGOÀI repo)
QLAB_ACCOUNTS=<file ngoài repo> QLAB_ACCOUNT_RULES=<account_rules.json> QLAB_SRC_DIR=qlab/release \
  python experiments/qlab/orchestrate.py
# 4) phân tích
python experiments/qlab/analyze_v15.py --family P1
```

Các biến tuỳ chỉnh và giá trị mặc định: `QLAB_TIER_TRIES` (5), `QLAB_QUEUE_TIMEOUT` (900 s), `QLAB_MAX_GPU_PER_ACC` (2), `QLAB_MAX_CPU_PER_ACC` (5).

## IX.6 Luật quyết định

| Tình huống | Hành động |
|---|---|
| Cổng K1–K7 đạt hoặc không đạt | Theo bảng §VI.4. Ghi D-mục vào `state/decision_log.md` ở trạng thái "Chờ người dùng" nếu là đổi hướng |
| Job lỗi | Phân loại theo `orchestrate.py` (OOM / quota / mạng / code). OOM 70B: tăng `reserve_gb`, giảm `n_resident`. Lỗi code: dừng họ job, sửa, chạy lại test |
| Kết quả "quá tốt" (> 50% so với baseline mạnh) | Tái lập (seed khác + mô hình khác) trước khi ghi |
| Kết quả mâu thuẫn giữa WikiText và C4 | Báo cáo cả hai. Không chọn bộ có lợi |
| Prior art mới xuất hiện (watch query 2 tuần/lần) | Ghi vào Phần III (phiên bản mới). Nếu phủ claim thì báo chủ dự án |

## IX.7 Cập nhật kho tri thức

Sau mỗi họ thí nghiệm:

1. `RESULTS_V15_*.md` (script sinh).
2. Thêm mục vào `positive_findings/` hoặc `negative_findings/`, có bằng chứng và đường dẫn job.
3. Thêm dòng vào `state/decision_log.md` nếu có quyết định.
4. Cập nhật `state/STATUS.md` bằng một phiên bản mới (không xoá phiên bản cũ).
5. Chạy lại `state/watch_queries.md` mỗi 2 tuần.

## IX.8 Mẫu bàn giao (cuối mỗi phiên)

```markdown
## Handoff <ngày> — phiên <id>
- Completed: <job ids + kết quả một dòng mỗi job, nhãn bằng chứng>
- Blocked: <job + lý do + cần gì>
- Gates: <K? trạng thái>
- GPU-h dùng: <thực> / còn lại theo tài khoản (không ghi tên tài khoản)
- Next exact action: <một lệnh hoặc một file cụ thể>
- Files changed: <danh sách>
```

## IX.10 Không được làm
- Không so "bit" mà bỏ metadata.
- Không gộp NLL giữa các tokenizer khác nhau.
- Không đưa token, tên tài khoản hay đường dẫn cá nhân vào repo.
