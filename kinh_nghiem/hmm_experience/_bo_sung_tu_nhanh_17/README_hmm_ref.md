# Tham chiếu: kinh nghiệm điều phối Kaggle (task / CPU / GPU) từ dự án HMM-Develop

Thư mục này là bản sao **chỉ để đọc**, lấy từ repo `lhaochen118-ship-it/HMM-Develop`, nhánh `hmm-core-localization`, commit `40911ff41a69fe1000bc768ef7fa46cc9c06a042`, ngày 08/12/2026. Không sửa file ở đây. Bộ điều phối của Quantization nằm ở `experiments/qlab/orchestrate.py` và đã áp dụng các điểm bên dưới.

Đã kiểm tra: không file nào chứa token Kaggle. `tools/kag.sh` đọc token từ `$SP/secrets/accounts.tsv`, file này nằm ngoài repo.

## Nội dung

| File | Nội dung |
|---|---|
| `docs/ENGINEERING_LESSONS.md` | Quy tắc R1–R21: mỗi lỗi đã mắc kèm một biện pháp tự động |
| `docs/07_HA_TANG_VA_QUY_TAC.md` | Hạ tầng, tài khoản, runner CPU/GPU, quy tắc bắt buộc |
| `docs/CHIEN_LUOC_CHIA_VIEC.md` | Chiến lược chia việc CPU/GPU đa tài khoản: mô hình chi phí, gói job, điều phối trực tuyến, runbook, danh mục lỗi không tối ưu, checklist |
| `docs/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`, `docs/HUONG_DAN_L4x4.md` | Cách xin L4×4 và số đo thực tế |
| `sched/gpu_dispatch.py` | Bộ điều phối GPU: RTX → L4 → T4, guard, cancel bằng SDK, sổ slot chung, ledger, nhân bản job chạy chậm |
| `sched/orchestrate.py`, `plan.py`, `costs.py`, `sources.py`, `accounts.py` | Điều phối CPU: kế hoạch, mô hình chi phí, nguồn dữ liệu, gate rate-limit |
| `sched/test_*.py` | Test với Kaggle giả lập |
| `sched/gpu_ledger.jsonl` | 156 lần chạy GPU thật: 107 RTX thành công trên 21 tài khoản, 1 L4 thành công, 10 L4 ra NO_GPU |
| `kaggle/gpu_guard.py` | Guard GPU: in `GPU_OK <tên> <số GPU>` hoặc `NO_GPU`, rồi thoát với mã 97 |
| `tools/kag.sh`, `tools/collect.sh` | Wrapper CLI đọc token từ scratchpad, và công cụ thu kết quả |

## Các điểm quyết định (đã áp dụng vào `qlab/orchestrate.py`, xem A18 trong `LESSONS_LEARNED.md`)

1. **Cách xin GPU (trường quyết định là `competition_sources`):**

   | Tầng | `machine_shape` | `competition_sources` | GPU |
   |---|---|---|---|
   | RTX PRO 6000 | `NvidiaRtxPro6000` | `["generalist-gaming-agent"]` | 1 (đôi khi 2) |
   | L4 ×4 | `NvidiaL4` (không phải `NvidiaL4X4`) | `["gemma-4-developer-agent"]` | 4 |
   | T4 ×2 | `NvidiaTeslaT4` | không có | 2 |

   Thiếu grant cuộc thi thì Kaggle âm thầm cấp T4. Một số tài khoản còn bị cấp máy CPU.
2. **Ngoại lệ tài khoản:**
   - `acc29` và `acc16` chỉ dùng được T4.
   - `acc27` không có quyền L4.
   - Lỗi "must accept this competition's rules" thì loại cặp (tài khoản, tầng) vĩnh viễn, không tính là một lần thử.
3. **Guard GPU là bước đầu tiên của mọi kernel.** Khoảng 10% phiên GPU ra máy CPU-only mà Kaggle vẫn báo COMPLETE. Gặp NO_GPU thì đẩy lại ngay, coi là lỗi hạ tầng, không phải lỗi code.
4. **Phân loại lỗi:**
   - Lỗi hạ tầng (kẹt hàng đợi, NO_GPU, OOM máy, bị huỷ từ ngoài): đẩy lại.
   - Lỗi code (traceback sau `GPU_OK`, SyntaxError, nguồn không hợp lệ): dừng, báo lỗi, không đẩy lại.
5. **Lỗi "Maximum batch GPU session count":** tài khoản nghỉ 5 phút, job chuyển sang tài khoản khác, không tính là một lần thử.
6. **Mỗi tài khoản tối đa 2 phiên GPU**, cộng chung RTX, L4 và T4.
7. **Gate API:** mọi lời gọi Kaggle cách nhau ít nhất 1.5 s. Gặp rate-limit thì nghỉ 90 s.
8. **Job chạy chậm** (quá 2 × median, hoặc quá 2 × `expect_min`) được nhân bản một lần sang tài khoản khác. Bản xong trước thắng, các bản còn lại bị huỷ.
9. **Trạng thái ghi atomic sau mỗi thay đổi.** Chạy lại cùng lệnh sẽ tiếp tục từ chỗ dừng, không đẩy trùng.
10. **CPU:** job dài hơn 10 phút không chạy cục bộ, vì container có thể khởi động lại. Song song bằng tiến trình, theo công thức làn × ipar = 4 vCPU.
