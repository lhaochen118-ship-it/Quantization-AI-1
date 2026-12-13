# kinh_nghiem/ — Kinh nghiệm vận hành chuyển từ repo cũ `Quantization-AI-`

Toàn bộ **kinh nghiệm vận hành** (Kaggle CPU/GPU, tài khoản/slot/quota, chia luồng/chia việc, bài học code, quy tắc tối ưu thời gian/token/GPU-giờ, bài học phương pháp nghiên cứu) và **code vận hành dùng lại được** của repo cũ, gộp từ mọi nhánh ngày 11/12/2026.
**Không** chứa kết quả nghiên cứu của phương pháp lượng tử hoá cũ (hợp đồng clean-room): danh sách những gì cố ý để lại ở mục 5.

- Nhánh nguồn (repo cũ, chỉ đọc bằng `git show`): `origin/main` (`4d158e1`), `origin/17` (`545c977`) = `claude/trusting-euler-xidv0f`, `origin/claude/adoring-knuth-kq9at3` (`38329d0`), `origin/claude/focused-sagan-wln53f` (`81a9ff2`) = `claude/robust-fisher-seqnorm-allocation`, `origin/gpu-tier-quant` (`d5c1cee`).
- **Ẩn danh:** mọi tên tài khoản Kaggle chỉ xuất hiện dưới dạng alias (`accNN`, `kNN`, `tNN`). Bảng ánh xạ tên thật KHÔNG nằm trong repo. Không có token nào trong thư mục này (kiểm bằng `_cong_cu/check_id_coverage.py`).
- Đường dẫn được trích dẫn bên trong các file (`experiments/qlab/...`, `research/...`, `positive_findings/...`) là đường dẫn **repo cũ**.

## 1. Mục lục

| Thư mục / file | Nội dung | Số file |
|---|---|---:|
| [`experience_faults/`](experience_faults/README.md) | 239 lỗi đã mắc (9 file chủ đề), bản gộp mọi nhánh | 10 |
| [`experience_good/`](experience_good/README.md) | 202 cách làm hay (9 file chủ đề), bản gộp mọi nhánh | 10 |
| [`quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md`](quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md) | Quy tắc vận hành Kaggle: **mục 0 = quy tắc hiện hành mới nhất**, mục 1–7 nguyên văn bản cuối, mục 8 lịch sử cập nhật | 1 |
| [`quy_tac_toi_uu/`](quy_tac_toi_uu/README.md) | T1–T10 (token, code, giờ máy, slot, thời gian chủ dự án) + CHECKLIST, kèm lịch sử | 2 |
| [`tai_lieu_van_hanh/`](tai_lieu_van_hanh/) | `CLAUDE_cu_hop_nhat.md`; `06_agent_operating_manual.md`; `04_experimental_protocol.md`; `HANDOFF_ops_trich.md` (HANDOFF V10–V16, phần hạ tầng); `PIPELINE_ops_trich.md` (chia việc, nhịp vận hành V15/V17); `master_plan_v10_agent_manual_trich.md` (quy tắc bất biến, luật quyết định, mẫu bàn giao); `research_V17.5_V17.6_ops_trich.md`; `LESSONS_LEARNED_bang_anh_xa.md` (ID cũ A*/B*/C* → ID mới); `templates_cu/` (5 mẫu: decision log, experiment/hypothesis card, paper note, reviewer checklist) | 13 |
| [`hmm_experience/`](hmm_experience/README.md) | Nguyên bộ `hmm_experience/` của `origin/main` (kinh nghiệm HMM-Develop: 108 bài học vận hành, 72 bài học phương pháp, `src/` gồm bộ điều phối `sched/`, `gpu_guard.py`, L4x4 runner, automation). `_bo_sung_tu_nhanh_17/`: 2 README chỉ có ở `origin/17:sources/hmm_develop/` (mọi file khác của `sources/hmm_develop/` trùng nội dung với `hmm_experience/`) | 109 |
| [`code_tham_khao/`](#3-code_tham_khao) | Code vận hành tham khảo, chép nguyên văn + khối chú thích nguồn | 13 |
| [`_cong_cu/check_id_coverage.py`](_cong_cu/check_id_coverage.py) | Kiểm mọi ID ở mọi nhánh đều có trong bản gộp + quét token | 1 |

Tra cứu: `grep -rn "<ID>" kinh_nghiem/experience_*` hoặc `grep -rni "<từ khoá>" kinh_nghiem/`. Không đọc cả file dài.

## 2. TOP quy tắc áp dụng cho dự án mới (mỗi dòng dẫn ID; chi tiết: `grep -rn <ID>`)

**A. Máy RTX PRO 6000 và metadata**
1. Kernel RTX PRO 6000: `"machine_shape": "NvidiaRtxPro6000"` + `"competition_sources": ["generalist-gaming-agent"]` + `"enable_internet": false` + `"enable_gpu": true`; đúng một grant, không dùng cờ `--accelerator`, không `NvidiaL4X4` (QL-A17, QL-A18, QL-B2, HMM-OPS-02, HMM-OPS-04).
2. Sai/thiếu là Kaggle **âm thầm** cấp T4 hoặc CPU: dòng đầu mọi kernel GPU là guard `nvidia-smi` → in `NO_GPU` và thoát trong vài giây; sau push kiểm `kernels pull -m` (`docker_image` loại `private-byod`, `keywords: ["gpu"]`) (QL-A14, HMM-OPS-03, QL-A51).
3. Tài khoản phải verify + accept luật cuộc thi `generalist-gaming-agent`; lỗi "must accept this competition's rules" → loại cặp (tài khoản, tầng), không tính là lần thử; báo chủ dự án bấm accept rồi gỡ loại (QL-A51, QL-A62).
4. Máy RTX: ~95 GB VRAM, giới hạn container ~188 GB RAM, 48 CPU; file ghi vào `/tmp` tính vào RAM container; bộ nhớ pinned không trả lại tới khi tiến trình kết thúc; OOM host không để traceback → log `memory.stat` ở mỗi bước (QL-A46, QL-A48, `tai_lieu_van_hanh/HANDOFF_ops_trich.md` §10).
5. Không dùng L4 trừ khi chủ dự án cho phép. T4 chỉ cho job `t4_ok` (đỉnh ≤ 14–16 GB gồm logits[T, vocab] fp32, an toàn fp16, < 12 h) trên tài khoản đã chứng minh chạy T4 (QR-G02, QL-A53, QL-A22, QL-A10).

**B. Hàng đợi, timeout, huỷ**
6. QUEUED quá **35 phút** trên RTX → huỷ, **chỉ khi status xác nhận QUEUED**; không bao giờ huỷ job RUNNING hoặc trạng thái chưa rõ (429) (QL-B10, QL-A30, `quy_tac_van_hanh` §0.1).
7. Sau huỷ: kiểm tra TOÀN BỘ code (compile, metadata, test release, log lần trước) → sửa triệt để cả file anh em → release xanh → đẩy lại; 5 lần không chạy trên một tài khoản → đổi tài khoản (`MOVE-ACC`) (QL-A41, QL-A56, `quy_tac_van_hanh` §0.1).
8. Huỷ/đẩy lại làm mất vị trí hàng đợi (từng đo 10–32 phút tới output đầu) nên không huỷ sớm hơn ngưỡng; treo khi RUNNING = 2 × median cùng họ job/tầng; phiên bị cắt ở 12 h → ngân sách thời gian + ghi theo biến thể + resume (QL-B6, QL-A30, QL-A25, HMM-OPS-10, HMM-GAP-2).
9. Nhóm tài khoản chưa dùng trong phiên: đẩy 1 probe 1 dòng cho mỗi loại máy trước khi đẩy hàng loạt; CPU/T4 chỉ trên tài khoản đã chứng minh; job CPU QUEUED > 30 phút trên tài khoản chưa chứng minh → huỷ, đổi tài khoản (QR-A01, QR-A04).

**C. Slot, tài khoản, quota**
10. Mỗi tài khoản **2 phiên GPU + 5 phiên CPU** cùng lúc; lấp đầy một tài khoản rồi mới sang tài khoản kế; slot trống → đẩy job mới ≤ 30 s; plan đợt sau sẵn trước khi đợt hiện tại cạn (T6, T7, QL-G-V16-3, QL-A57).
11. Đồng bộ bộ đếm slot bằng `kernels list --mine` lúc khởi động và sau PUSHFAIL "Maximum batch … session count" (lỗi này không tính là lần thử; tài khoản nghỉ 5 phút) (QL-A59, HMM-OPS-07).
12. Quota GPU 30 h/tuần/tài khoản (RTX cũng trừ, không dùng là mất khi làm mới); mỗi phiên tốn ~15 phút khởi động → gom biến thể và pha chung vào một phiên (`HANDOFF_ops_trich.md` §10, QL-B7, QL-B12).
13. Bỏ tài khoản bằng danh sách `retired`, không gỡ token khi tài khoản còn kernel; file quy tắc tài khoản để ngoài repo (QL-A50, QL-A31).
14. CPU Kaggle chạy song song GPU Kaggle; CPU container Claude chỉ để điều phối, git, test nhanh, việc < 10 phút (T9, QL-B13, QL-B5).

**D. Tài sản offline**
15. RTX không có internet: mọi model/data/wheel phải có offline (dataset hoặc kernel tài sản) **trước** khi đẩy; kiểm khả dụng offline ngay lúc sinh plan; job nằm TODO > 30 phút có slot trống → đọc nhánh chọn tài khoản (QL-A54, QR-A03, QL-A21).
16. Model giấy phép hạn chế (Llama, Qwen2.5) → kernel tài sản private trên từng tài khoản; dữ liệu/kết quả dùng lại → một dataset public dùng chung, tài khoản khác chỉ mount (T5, QL-A21).
17. Bẫy dataset/script: không nén `.gz` (tự giải nén), không symlink (zip rỗng), nhiều thư mục → `--dir-mode zip`, output private không mount chéo tài khoản, script > ~1 MB bị từ chối → đưa payload vào dataset (QL-A24, HMMREF-R6, QR-A03, HMM-OPS-18, HMM-OPS-09, HMMREF-R5).
18. Nạp model từ `/kaggle/input` (gcsfuse): đọc tuần tự, khối lớn, nhiều luồng (~1,1 GB/s); nạp model từng ăn 38,5 % GPU-giờ → đo riêng thời gian nạp (QL-A40).
19. Môi trường chạy launcher phải cho phép host HF (huggingface.co, xethub, cdn) và `www.kaggleusercontent.com` (tải output) (QR-A02, QR-A03).

**E. Giới hạn API**
20. Một cổng API chung, ≥ 1,5 s giữa hai lời gọi (mọi luồng/tiến trình/agent); 429 → mọi luồng nghỉ 90 s, thử lại ≤ 3 lần, không đánh lỗi job; cache quota tốt gần nhất, không bao giờ để 429 đưa quota về 0 (QL-A49, HMM-OPS-13, HMM-OPS-32, HMM-GAP-5).
21. `kernels status` bị rate-limit theo IP → ngừng gọi status 15 phút; trạng thái chưa rõ không bao giờ kích hoạt hành động phá huỷ; không bắn API dồn dập ngay sau khi khởi động lại (QL-B10, HMM-OPS-12, QL-A49).
22. `kernels output` có thể cắt cụt âm thầm hoặc 429 khi nhiều file → kiểm tải đủ, dùng `--file-pattern` khi chỉ cần log/meta (HMM-OPS-15, HMMREF-L6).

**F. Phân loại lỗi**
23. Phân loại trước khi retry: hạ tầng (kẹt hàng đợi, NO_GPU, bị huỷ, 429) → đẩy lại; CODE (traceback sau `GPU_OK`) → `NEEDS_FIX`, dừng; OOM → dừng chờ người xem; không bao giờ đẩy lại y nguyên lỗi xác định (QL-A27, HMM-CORE-4, QL-A20, QL-A26).
24. Một job NEEDS_FIX CODE → giữ ngay mọi job anh em (cùng loại/cờ) chưa chạy tới khi có release sửa: một lỗi chỉ trả giá một lần (QL-A58).
25. Lỗi lặp trên cùng tài khoản phải đổi lựa chọn tài khoản (NO_GPU 2 lần → `TIER-COOL` 2 h; retry một lần trên tài khoản KHÁC) (QL-A51, HMM-OPS-45).
26. Kernel COMPLETE ≠ job thành công: kiểm marker/kết quả trong output (HMM-OPS-11).

**G. Ẩn danh và bí mật**
27. Token Kaggle/HF chỉ qua biến môi trường của từng lệnh; không bao giờ vào file, repo, memory, log; quét `KGAT_` trước mỗi commit (HMMREF-SEC, QL-A31).
28. Repo public: tên tài khoản → alias, bảng ánh xạ ngoài repo; thứ tự commit: ẩn danh → `git add` → quét tên thật + token trên phần **staged** → có kết quả thì `git reset` và dừng; chỉ commit thư mục kết quả đã xong; hook pre-commit không theo clone (QL-A31, QL-A55, QL-A68, QL-A69, NEW-20261210-1).

**H. Container, orchestrator, check-in**
29. Container phiên Claude bị thu hồi khi chat rảnh → orchestrator chỉ sống trong lúc có lượt: việc ĐẦU TIÊN mỗi lượt là kiểm tiến trình orchestrator, chết thì khởi động lại (script từ chối chạy với 0 tài khoản, đọc dòng START kiểm số tài khoản) và bật lại auto-commit; muốn chạy liên tục thì đặt orchestrator ở môi trường bền (QL-A57, QL-B13, HMM-OPS-93).
30. Không `sleep`/poll tiền cảnh trong turn; dùng lịch đánh thức (`send_later`) theo thời gian job thật, ≤ 15–30 phút khi còn job chạy và slot trống; không làm phiền chủ dự án (QL-A60, QL-B9, VQ-3, T8).
31. Khoá một orchestrator duy nhất; state ghi nguyên tử, chạy lại đúng lệnh là resume; ledger mỗi lần thử; dữ liệu giá trị không chỉ nằm trong scratchpad (HMM-GAP-11, HMM-OPS-28, HMM-OPS-34, HMM-OPS-91).
32. Chỉ ghi job dùng loại job/tính năng mới vào plan **sau khi** release chứa code đó đã xanh (QL-A61).
33. Chính sách điều phối là code có test với Kaggle giả lập; sửa orchestrator → chạy ≥ 1 vòng `main()` giả lập trước khi khởi động lại (NEW-20261210-5, QL-CHK-13, QL-A15).

**I. Checklist code trước khi đẩy job**
34. Release đóng băng sau khi chạy đủ test; kernel chỉ dựng từ release; mỗi kết quả mang sha release, phần cứng, precision (QL-B1, `code_tham_khao/experiments_qlab/release.py`).
35. Chạy thử ở **đúng kích thước thật** cho mọi bước; tính trước bộ nhớ đỉnh từng bước (token × chiều × byte, cả bản tạm, cả logits fp32); job CPU ước RAM với model **lớn nhất** trong plan (QL-A42, QL-A43, QL-A45, QL-A47, QL-A2, QL-A65).
36. Sửa một lỗi → `grep` mọi chỗ tương tự (file anh em) + thêm assert bất biến (QL-A41, QL-A56).
37. Số học: T4 không có bf16, fp16 dễ tràn; hệ tuyến tính nhỏ dạng batch giải trên CPU fp64; thử nhanh mọi phép `torch.linalg` trên đúng loại GPU đích (QL-A22, QR-G01).
38. Không giả định tên lớp/kiến trúc model; hook không được trả giá trị; kiểm log sớm ~3 phút sau push (QL-A29, QL-A36, QL-CHK-7).
39. Phương pháp: khoá protocol trước khi có số, lệch thì ghi deviation; không chọn biến thể trên tập test; baseline mạnh nhất và đã chẩn đoán; smoke chỉ để bắt lỗi; kiểm ô khả thi trước khi khoá (QL-A23, QL-C4, QL-C3, QL-A34).
40. Thời gian chủ dự án quan trọng nhất; job đạt gate thì đẩy ngay job đợt sau (không chờ hết đợt); gộp thí nghiệm có chung bước đắt vào một job (T8, T10, QL-B7, `research_V17.5_V17.6_ops_trich.md` D-175-02).

## 3. code_tham_khao/

Chép **nguyên văn** (chỉ thêm 4 dòng chú thích nguồn ở đầu file `.py`/`.sh`; file `.json` không có chú thích nên ghi nguồn ở đây). Đã quét: không token, không tên tài khoản thật.

| File | Nguồn (repo cũ) | Vai trò |
|---|---|---|
| `experiments_qlab/orchestrate.py` | `origin/17:experiments/qlab/orchestrate.py` (bản mới nhất, = adoring/focused) | Điều phối đa tài khoản: vòng RTX 35 phút, `MOVE-ACC`, TIER-COOL, slot 2 GPU + 5 CPU, cổng API 1,5 s + 429 backoff, cache quota, phân loại lỗi, hold anh em |
| `experiments_qlab/test_orchestrate_policy.py` | `origin/17:experiments/qlab/test_orchestrate_policy.py` | Test chính sách với Kaggle giả lập |
| `experiments_qlab/release.py` | `origin/17:experiments/qlab/release.py` (mới hơn bản adoring: thêm `test_v17`, `plan_v17`) | Chạy toàn bộ test rồi đóng băng release + sha |
| `experiments_qlab/build_jobs.py` | `origin/17:experiments/qlab/build_jobs.py` | Dựng script kernel tự chứa: guard GPU, chế độ offline, pin thư viện |
| `experiments_qlab/assets_kernel.py`, `reshard_kernel.py` | `origin/17:experiments/qlab/` | Kernel CPU (có internet) stage model/data offline; chia model theo layer thành safetensors |
| `experiments_qlab/qlab.py` | `origin/17:experiments/qlab/qlab.py` | Thư viện lõi HỖN HỢP: nạp model (`load_model`, `load_model_layered` có sha256 + đọc nhiều luồng), `OffloadEngine`, đo bộ nhớ host, provenance — cùng code lượng tử hoá của phương pháp cũ (chỉ để tham khảo) |
| `experiments_qlab/jobs.py` | `origin/17:experiments/qlab/jobs.py` | HỖN HỢP: harness đánh giá chung (zero-shot loglik theo ngân sách token, GSM8K sinh theo lô, NLL theo đoạn) + các job của phương pháp cũ |
| `experiments_qlab/ops/start_orch.sh` | `origin/17:experiments/qlab/ops/start_orch.sh` | Khởi động orchestrator tách rời, từ chối khi 0 tài khoản (QL-A57) |
| `experiments_qlab/ops/account_rules.anon.json`, `assets.anon.json` | `origin/17:experiments/qlab/ops/` | Mẫu quy tắc tài khoản (`t4_only`, `no_l4`, `retired`) và sổ tài sản offline theo tài khoản (ẩn danh) |
| `research_ops/kq.py` | `origin/claude/adoring-knuth-kq9at3:research/ops/kq.py` | Launcher gọn: lấp 2 GPU + 5 CPU/tài khoản, gap 1,6 s, 429 backoff, phân loại lỗi, alias `kNN`, `QR_CPU_ALIASES` |
| `research_shared/lmio.py` | `origin/claude/adoring-knuth-kq9at3:research/shared/lmio.py` | Hạ tầng chung: tìm asset Kaggle offline, nạp model, lấy mẫu tài liệu |

Code HMM (bộ điều phối `sched/`, `gpu_guard.py`, runner L4x4, `kaggle_run.py`, `poll_pull.py`…) nằm trong `hmm_experience/src/`.

## 4. Ghi chú gộp và điểm chưa rõ

- **Kiểm phủ ID** (`python3 _cong_cu/check_id_coverage.py`): 411 ID khác nhau ở mọi nhánh, 411 có trong bản gộp, thiếu 0, trùng 0; quét thêm toàn bộ lịch sử git của `experience_*` cũng không có ID nào khác. `origin/main` không có `experience_*`.
- Chỉ 2 ID khác nội dung giữa nhánh: `QL-A51` (nhánh `17` có thêm đoạn "Bổ sung V17" → giữ bản `17`) và `NEW-20261210-1` (khác do tên thật ở `gpu-tier-quant`; sau ẩn danh trùng nhau).
- Mục V15–V17 mà các nhánh cũ đặt ở cuối nhóm "Kế thừa HMM-Develop" được gom vào nhóm "Dự án Quantization-AI — mục bổ sung V15–V17" ở cuối mỗi file; số mục mỗi nhóm và dòng "Tổng" đã tính lại (bản cũ ghi lệch).
- Một tài khoản dataset dự phòng trong repo cũ chưa từng có alias; khi chuyển đã gán alias mới `acc99`.
- `QL-C1`–`QL-C4` (bài học phương pháp có kèm vài số liệu của phương pháp cũ) được giữ vì nằm trong `experience_*` (yêu cầu hợp đủ mục). Không dùng các số đó làm bằng chứng cho dự án mới.
- Quy tắc trong `CLAUDE_cu_hop_nhat.md` ("RTX 5 lần × 15 phút → L4") và `QLAB_QUEUE_TIMEOUT` 900 s trong một số trích đoạn đã lỗi thời; quy tắc hiện hành: `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` mục 0.
- README cũ của `experience_*` nhắc nhánh `claude/clever-gauss-lbmp49` (nguồn VQ-*/CQ-*): nhánh này không có trong các nhánh đã fetch.

## 5. Không chuyển (clean-room) — để tra lại khi cần

Kết quả/khám phá về các phương pháp lượng tử hoá cụ thể của dự án cũ. Xem bằng `git -C /home/user/Quantization-AI- show <nhánh>:<đường dẫn>`.

| Nhánh | Đường dẫn | Nội dung |
|---|---|---|
| `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f`, `gpu-tier-quant` | `positive_findings/` (`README.md`, `V9_handoff_phase1-5.md`, `tier_quant_V10_V14.md`; + `tier_quant_V15.md`, `tier_quant_V16.md` từ adoring/focused/17; + `tier_quant_V17.md` chỉ ở `17`) | Kết quả dương (ID `QL-C*` có số liệu, `TQ-*`, `V16-*`) |
| như trên | `negative_findings/` (`README.md`, `V9_handoff_phase1-5.md`, `tier_quant_V10_V14.md`; + `tier_quant_V15.md` từ adoring/focused/17; + `tier_quant_V17.md` chỉ ở `17`) | Kết quả âm/null |
| `17` (506 thư mục job), adoring/focused (413), `gpu-tier-quant` (286) | `experiments/results/` | Output job (jsonl, nll_*.pt, log, provenance) |
| `17` (đủ nhất), các nhánh khác (tập con) | `experiments/qlab_docs/RESULTS_V10.md` … `RESULTS_V17_W2.md`, `RESULTS_V10_INTERPRETATION.md`, `REPORT_V15_V16.md`, `DIRECTIONS_V16.md`, `KV_SD_MECHANISM.md`, `PROTOCOL_V11`…`V15.md`, `PROTOCOL_V17_W1..W3.md`, `PLAN_V14.md`, `RUN_PLAN_V10.md`, `PIPELINE_V15.md` §2/§4, `PIPELINE_V17.md` §1/§2 | Kết quả, giả thuyết, protocol của phương pháp cũ |
| `17`, adoring, focused, `gpu-tier-quant` | `experiments/qlab_docs/HANDOFF.md` §1.1–1.2, §2–8, §12–14, §15.1, §15.3, §15.5a, §15.6, §16; `HANDOFF_V16.md` §1, §2, §3 (cú pháp `fisher_srcs`), §5 | Phần nghiên cứu của handoff (phần vận hành đã trích vào `tai_lieu_van_hanh/HANDOFF_ops_trich.md`) |
| `17`, adoring, focused, `gpu-tier-quant` | `experiments/results_v1*.json`, `experiments/results_tables.json`, `experiments/analysis/` (SMOL_DIAGNOSIS, V11_AUDIT, THEORY_V14, smol_diag_*, `v17/` ở `17`) | Bảng số, phân tích, chẩn đoán |
| `17` (`plan.json`, `plan_v14..v17.json`), adoring/focused (`plan.json`, `plan_v14..v16.json`), `gpu-tier-quant` (`plan.json`, `plan_v14.json`) | `experiments/qlab/plan*.json`, `make_plan*.py`, `analyze*.py`, `tier_slim.py`, `speed.py`, `stage_v15.py`, `v15_jobs.py`, `probes/`, `test_*` (trừ `test_orchestrate_policy.py`) | Plan và code riêng của phương pháp cũ |
| `claude/adoring-knuth-kq9at3` | `research/V17.5_CKVC/*` (KB 14 file, `code/ckvc/`, `results/`, `plan_v175.json`), `research/V17.6_CellGuard/*` (KB 14 file, `code/cellguard/`, `plan_v176.json`) | Nội dung khoa học V17.5/V17.6 (phần vận hành của DECISION_LOG/NEXT_ACTIONS đã trích) |
| `17`, adoring, focused | `docs/master_plan_v10/*` (trừ phần quy trình của `09_agent_manual.md` đã trích) | Kế hoạch nghiên cứu V10 |
| mọi nhánh | `docs/00_overview.md`…`03_deep_dives/`, `05_paper_and_release.md`, `07_idea_bank.md`, `RESEARCH_PLAN.*`, `handoff/` (V9, V17, V17.5_V17.6), `integration/`, `sources/branch_readmes/`, `*.zip`, `*.pdf` | Kế hoạch/ý tưởng/hồ sơ nghiên cứu của dự án cũ |

Không chuyển vì không còn giá trị dùng lại: `state/*` (mẫu trạng thái trống, `budget.md` chưa điền), `research/ops/state_anon.json` (trạng thái job V17.5/V17.6; ghi chú duy nhất đáng giữ đã đưa vào `research_V17.5_V17.6_ops_trich.md`).
