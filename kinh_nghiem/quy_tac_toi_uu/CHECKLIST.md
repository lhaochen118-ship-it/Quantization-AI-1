# Checklist áp dụng quy tắc tối ưu T1–T7

> **Bản GỘP cho Quantization-AI-1 (11/12/2026).** Nội dung giống nhau ở nhánh `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f` (blob `b164b48`); `gpu-tier-quant` (blob `7d6ff6c`) chỉ khác ở tên tài khoản thật (đã ẩn danh). Checklist chưa có mục riêng cho T8–T10: xem `README.md` và mục "Bổ sung T8–T10" cuối file. Đường dẫn là của repo cũ.
> Mỗi dòng là một việc cụ thể, kèm ID kinh nghiệm làm bằng chứng. ID tra trong `experience_faults/` và `experience_good/` (dùng `grep -rn "<ID>" experience_*`).
> Phát hiện thêm cách tiết kiệm nào thì bổ sung vào đây và vào `experience_good/`.

## T1 — Giảm 50% token của Claude Agent (không giảm chất lượng)

**Đọc ít mà đúng:**
- [ ] Bắt đầu phiên bằng `CLAUDE.md`, rồi chỉ mở file chỉ mục (README của từng thư mục). Không đọc cả repo.
- [ ] Tìm bằng `grep -rn`/`rg` theo ID (`QL-A18`, `H-70B`) hoặc từ khoá, rồi đọc đúng đoạn bằng `sed -n 'a,bp'`. Không mở nguyên file dài như `qlab_docs/HANDOFF.md` (745 dòng), `jobs.py`, `speed.py`.
- [ ] Không đọc lại file vừa sửa hoặc vừa đọc. Không in log thô: lọc bằng `grep -E 'ERROR|DONE|RESULT|Traceback' | tail`.
- [ ] Kết quả JSON lớn thì tóm tắt bằng script vài dòng (mean, CI, W/T/L), không in cả file.

**Làm ít vòng mà chắc:**
- [ ] Gộp các lệnh độc lập vào một lần gọi. Gọi công cụ song song khi không phụ thuộc nhau.
- [ ] Không poll trong turn và không `sleep`. Dùng lịch đánh thức (`send_later`) với khoảng cách theo thời gian job thực tế (ví dụ job 1 h thì kiểm tra sau 60 phút, không kiểm tra mỗi 5 phút).
- [ ] Viết script tự động hoá thao tác lặp (pull, gộp, bảng kết quả) một lần rồi gọi lại, thay vì gõ lại lệnh dài mỗi phiên.
- [ ] Chỉ dùng subagent khi việc thật sự song song và độc lập, mỗi subagent nhận phạm vi hẹp. Không dùng subagent cho việc chỉ cần vài lệnh.

**Tài liệu gọn:**
- [ ] Handoff ngắn, có cấu trúc. Chi tiết để trong file chuyên đề, handoff chỉ trỏ tới.
- [ ] Mỗi sự thật chỉ ghi ở một chỗ (một nguồn sự thật). Chỗ khác chỉ trỏ tới bằng ID.
- [ ] Trả lời người dùng ngắn gọn, không lặp lại nội dung đã có trong file.

## T2 — Code tối ưu nhất có thể

- [ ] **Không tải lại model khi không cần.** Ở V13, nạp model chiếm 38.5% số GPU-giờ (QL-A40). Đọc shard tuần tự, theo khối lớn, nhiều luồng, rồi mới nạp. Ghi riêng thời gian nạp. Nạp quá 10% thời gian job thì phải điều tra.
- [ ] **Không lặp pha chung giữa các worker.** Pass 1, Fisher, κ, trace phải tính một lần thành artefact dùng chung. Lặp lại tốn 20–40% GPU-giờ (QL-B7).
- [ ] **Cache trạng thái trung gian** thay vì chạy lại toàn bộ model. κ-calibration từng chiếm 45% thời gian job (QL-B12).
- [ ] **Gói nhiều biến thể vào một phiên.** Mỗi phiên tốn khoảng 15 phút khởi động (boot, pip, compile) (QL-A44 phần hạ tầng). Dùng wheel offline để bỏ bước pip.
- [ ] **Vector hoá và chạy theo lô.** Không lặp theo token hay theo phần tử nếu làm được theo lô. Sigma-delta KV từng chậm 8× vì nghẽn ở số lần khởi chạy kernel (QL-A12).
- [ ] **Chia đoạn mọi phép tính trên vocab hoặc ma trận lớn** để vừa với GPU nhỏ nhất có thể nhận job (QL-A2, QL-A10).
- [ ] **Đo trước khi tối ưu:** profile từng pha. Tối ưu riêng lẻ chưa chắc là tối ưu của cả layer (QL-A44).

## T3 — Code chính xác tuyệt đối

- [ ] Mọi sửa đổi: `ast.parse`, đọc lại diff, rồi chạy unit test của module.
- [ ] Ra release đã test (`release.py`). Kernel chỉ được dựng từ release, không dựng từ bản đang sửa (QL-B1).
- [ ] Smoke test **chạy hết** trên mô hình tí hon của mọi kiến trúc được hỗ trợ (`test_jobs_smoke.py`). Test phải phủ cả cấu hình của GPU đích, không chỉ cấu hình T4 (QL-A22).
- [ ] Sửa lỗi ở một file thì tìm và sửa cùng lỗi ở các file anh em (QL-A41).
- [ ] Không giả định tên lớp hay cấu trúc model (QL-A29). Hook không được trả giá trị ngoài ý muốn (QL-A36).
- [ ] Đối chiếu với cài đặt tham chiếu khi có.
- [ ] Sửa bộ điều phối thì chạy ít nhất một vòng với Kaggle giả lập trước khi khởi động lại (QL-A15, `test_orchestrate_policy.py`).
- [ ] Checklist đầy đủ trước khi đẩy job: `experience_good/experiences_code.md` (mục `QL-CHK-*`).

## T4 — Giảm tối đa giờ CPU và GPU, giữ chất lượng

- [ ] **Chạy rẻ nhất trả lời được câu hỏi trước:** model nhỏ, ít ô, 1 seed để đi qua cổng; mở rộng chỉ khi cổng đạt. Dừng sớm nếu sau 25% ngân sách mà kết quả không thể đổi quyết định (`docs/06_agent_operating_manual.md` §2).
- [ ] **Không tính lại thứ đã có:** kiểm tra dataset public (T5) và kết quả trong `experiments/results/` trước khi đẩy job.
- [ ] **Đưa việc không cần GPU sang CPU Kaggle:** tokenize, re-shard model, tính GT, phân tích. Dựng tài sản offline trên CPU (QL-A40 quy tắc 2).
- [ ] **Chọn GPU vừa đủ:** job chạy được trên T4 ×2 thì đánh dấu `t4_ok` và giao cho `acc67`/`acc60`, để giữ RTX/L4 cho job lớn.
- [ ] **Ước lượng thời gian bằng số đo thật** của cùng họ job trên cùng tầng, tính cả pha đắt nhất (QL-A20, QL-A25).
- [ ] **Không đẩy lại y nguyên một lỗi xác định** (CODE/OOM): đọc log, sửa, rồi mới đẩy (QL-A20, QL-A26, QL-A27).
- [ ] **Audit sau mỗi đợt:** thời gian GPU thật sự đã đi đâu (nạp model, chờ, tính toán), rồi điều chỉnh đợt sau (QL-A40 quy tắc 4).
- [ ] Không giảm số seed, số mẫu đánh giá hay baseline dưới mức protocol đã khoá.

## T5 — Dataset public dùng chung

- [ ] Có dữ liệu hoặc kết quả dùng lại được thì tạo Kaggle dataset **public** trên `acc66`. Nếu bận thì dùng `acc99`. Ghi tên dataset vào `experiments/qlab_docs/HANDOFF.md`.
- [ ] Kèm manifest (sha256, revision, seed, cách tạo) để tái lập.
- [ ] Không nén `.gz`: Kaggle tự giải nén làm sai đường dẫn (QL-A24). Định dạng vector `.fbin`, GT `.npy`.
- [ ] Model có giấy phép hạn chế không đăng public được: dùng kernel tài sản private trên từng tài khoản (QL-A21).

## T6, T7 — Tận dụng và lấp đầy slot

- [ ] Mỗi tài khoản 2 phiên GPU và 5 phiên CPU. Lấp đầy tài khoản thứ nhất rồi mới sang tài khoản thứ hai. Orchestrator đã làm sẵn (`pick_account`). Với `launch.py` và file job viết tay thì gán theo đúng thứ tự này.
- [ ] Chia job CPU lớn thành nhiều shard độc lập để lấp đủ slot (ví dụ encode MSMARCO 5 shard × 200K).
- [ ] Theo dõi slot trống bằng lịch đánh thức. Có slot trống là đẩy job hàng đợi ngay.
- [ ] CPU của container Claude chỉ để điều phối, git, test nhanh và gộp kết quả nhỏ.

## Bổ sung T8–T10 (gộp 11/12/2026 từ `CLAUDE.md` nhánh `17` và `experience_*`)

- [ ] **T8:** không bắt chủ dự án chờ; check-in kích hoạt theo job trả về, không kiểm tra định kỳ dày đặc; không hỏi điều tự quyết được; báo cáo ngắn (feedback chủ dự án 11/12).
- [ ] **T9:** job CPU Kaggle chạy được thì đẩy cùng lúc với GPU; CPU local chỉ cho việc không chạy được trên Kaggle (điều phối, git, test nhanh) (QL-B13).
- [ ] **T10:** job đợt N đạt gate → đẩy ngay job đợt N+1 tương ứng; plan đợt sau phải viết sẵn trước khi đợt hiện tại cạn (QL-A57, QL-G-V16-3).

## Lịch sử
- 10/12/2026 `b84a90d`: tạo; dòng T3 có ví dụ "GPTQ fp64 khớp IST-DASLab tới 1e-10 (`direction_c/cq.py`)", T5 ghi dataset vào `handoff/HANDOFF_WORK.md` §5.
- 10/12/2026 `d5c1cee`: bỏ ví dụ hướng chỉ CPU; dataset ghi vào `experiments/qlab_docs/HANDOFF.md`.
- 11/12/2026: ẩn danh tên tài khoản (QL-A55).
