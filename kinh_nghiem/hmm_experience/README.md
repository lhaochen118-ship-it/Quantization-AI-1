# Kinh nghiệm từ HMM-Develop dùng cho Quantization-AI

Chọn lọc từ repo **HMM-Develop**, nhánh `hmm-core-localization`, commit `40911ff`. Gồm toàn bộ kinh nghiệm vận hành, quy trình chạy, kinh nghiệm code, chia luồng và chia việc, điều phối CPU/GPU trên Kaggle, và phương pháp nghiên cứu. Các mục này đều áp dụng được cho nghiên cứu lượng tử hoá LLM (weight/KV quantization) của repo này. Phần khoa học riêng của HMM/VPR (localization) không đưa vào.

> **Ẩn danh:** repo này public. Mọi tên tài khoản Kaggle trong tài liệu và mã đã được thay bằng `acc01`…`acc30`, ánh xạ nhất quán giữa các file. Không có token hay email nào. Token Kaggle chỉ được để trong scratchpad, `chmod 600`, và không bao giờ commit.

## Đọc theo thứ tự

| # | File | Nội dung |
|---|---|---|
| 1 | [`01_KINH_NGHIEM_VAN_HANH.md`](01_KINH_NGHIEM_VAN_HANH.md) | 108 bài học vận hành (L1–L108), xếp theo 8 nhóm: (1) cơ chế Kaggle: tầng GPU, metadata, quota, grant competition, offline/dataset, CLI; (2) điều phối và lập lịch; (3) multi-GPU L4×4; (4) song song CPU; (5) thực hành code và test; (6) giám sát, thu và gộp kết quả; (7) bàn giao và tài liệu; (8) chia việc cho agent. Mỗi bài có quy tắc, sự cố gốc kèm đường dẫn nguồn, và mục "Áp dụng cho Quantization-AI" ghi rõ ĐÃ CÓ / MỘT PHẦN / GAP. |
| 2 | [`02_KINH_NGHIEM_PHUONG_PHAP.md`](02_KINH_NGHIEM_PHUONG_PHAP.md) | 72 bài học phương pháp (L01–L72): pre-registration, tách calib/test, quy tắc GO/NO-GO/NI, thống kê, baseline công bằng, ablation và cơ chế, registry và tái lập, quy trình phiên, viết paper và novelty. Kèm 8 **template** dán trực tiếp (protocol, decision, issue, hypothesis, claim–evidence, failure analysis, handoff, plan wave) và **bộ công cụ thống kê** có công thức (paired cluster bootstrap, DerSimonian–Laird, Holm, W/T/L theo CI, non-inferiority δ=0.005 nats). |
| 3 | `src/` | Bản sao nguyên văn (đã ẩn danh) của các file nguồn HMM đáng giữ làm tham chiếu, giữ nguyên đường dẫn tương đối. Mục lục ở cuối trang này. |

Hai tài liệu 01/02 trích dẫn mã của orchestrator `experiments/qlab/` và `experiments/LESSONS_LEARNED.md`. Các file đó nằm trên nhánh làm việc `claude/gracious-euler-v8nigw`, sẽ vào main khi merge nhánh.

## 12 quy tắc cốt lõi

1. **Tầng GPU trên Kaggle**: khai báo đúng một `machine_shape` cho mỗi kernel.
    - RTX PRO 6000 = `NvidiaRtxPro6000` + `competition_sources: ["generalist-gaming-agent"]`.
    - L4×4 = `NvidiaL4` + `["gemma-4-developer-agent"]`.
    - T4 = `NvidiaTeslaT4`.
    - Grant competition bắt buộc `enable_internet: false`, nên model, dữ liệu và wheel phải nằm trong một **dataset dùng chung**.
    - Giá trị sai bị server âm thầm thay bằng tầng khác. Phải kiểm bằng `kernels pull -m` và `nvidia-smi` trong log.
2. **Guard GPU trong kernel**: không có GPU thì thoát ngay với mã riêng, không chạy chậm trên CPU. Khoảng 10% phiên "GPU" lên máy chỉ có CPU.
3. **Leo thang tầng có giới hạn**: RTX ×3 → L4 ×3 → T4. Sau 10 phút không có output thì huỷ và đẩy lại. Tài khoản không có grant thì loại khỏi tầng đó, không đếm là lỗi.
4. **Phân loại lỗi trước khi retry**: lỗi code hay OOM tất định → **không** đẩy lại y nguyên. Chỉ retry lỗi hạ tầng.
5. **Phần chung chạy một lần**: chia việc giữa các GPU/worker bằng hàng đợi động (`os.rename`), không chia tĩnh. Worker chết thì respawn ≤ 2 lần.
6. **Giới hạn phiên 12 h**: có ngân sách thời gian trong job, ghi kết quả theo từng biến thể và resume khi đẩy lại.
7. **API Kaggle có ngân sách**: gate gọi API giữa các tiến trình, poll thích ứng, hoàn tất suy ra từ log, gọi status thưa.
8. **Thu kết quả an toàn**: kiểm tải đủ, mỗi lần thử một thư mục, state nằm ở chỗ bền, ledger theo lần thử, mô hình chi phí học từ số đo.
9. **Release đóng băng**: test → gate → freeze. Mỗi dòng kết quả mang code SHA, phần cứng và precision.
10. **Protocol khoá trước khi đọc kết quả**:
    - Chọn biến thể và siêu tham số trên tập khác tập báo cáo.
    - Mỗi dòng kết quả mang nhãn mức bằng chứng.
    - Biến thể post-hoc đánh dấu †.
    - Kết quả âm báo như đã chạy.
11. **Thống kê cấp paper**:
    - Phép ước lượng: paired bootstrap theo cụm, Holm theo họ giả thuyết, gộp DerSimonian–Laird qua model/ô.
    - Cách đếm: thắng/hoà/thua theo CI.
    - Thiết kế: ≥ 3 seed calibration, baseline được tune ngang phương pháp.
12. **Tài liệu sống**:
    - Hồ sơ: STATE (3 việc tiếp theo + blocker), DECISIONS, ISSUES (run invalid/superseded giữ lại), HYPOTHESES (tiêu chí bác bỏ), claim–evidence matrix.
    - Handoff hợp nhất cho phiên mới.

## Ưu tiên áp dụng cho Quantization-AI (hợp nhất 01 + 02)

Trạng thái cập nhật ngày 2026-12-08, nhánh `claude/gracious-euler-v8nigw`.

| Ưu tiên | Việc | Nguồn | Trạng thái |
|---|---|---|---|
| Chặn | Không chọn biến thể trên tập test | 02-L07/L70 | **ĐÃ SỬA**: chọn trên C4, báo cáo wt2 (LESSONS A23). Qwen3-1.7B vẫn thắng 7/7. |
| Chặn | ≥ 3 seed calibration cho các ô chính | 02-L25 | GAP |
| Chặn | Khoá PROTOCOL + tập xác nhận chưa nhìn (model/dataset mới) | 02-L01/L03/L09 | GAP |
| Nặng | Phân loại lỗi CODE / OOM / INFRA, không retry y nguyên | 01-L29/L14/L30 | MỘT PHẦN: bài học A20/A22. Classifier chưa có trong code. |
| Nặng | Guard 12 h + resume theo biến thể | 01-L10/L54 | GAP |
| Nặng | Phần chung một lần + hàng đợi động giữa worker | 01-L50/L49/L51 | GAP |
| Nặng | Baseline: lưới GPTQ chọn theo calib, thêm baseline mixed-precision cùng bpw | 02-L30–L35 | MỘT PHẦN: best-GPTQ có act-order/fp32/damp |
| Nặng | Holm, gộp DL, W/T/L theo CI, cluster bootstrap | 02-L15/L16/L20 | MỘT PHẦN: có paired bootstrap theo cửa sổ |
| Nặng | Controls: random-tier, shuffled-Fisher, oracle allocation | 02-L04/L22/L23 | GAP |
| Vừa | 2 slot GPU mỗi tài khoản, xử lý `gpu_limit` | 01-L7/L31 | ĐÃ CÓ: `QLAB_MAX_GPU_PER_ACC=2` |
| Vừa | Gate API, poll thích ứng | 01-L32/L33 | MỘT PHẦN |
| Vừa | `verify_download`, thư mục theo lần thử, state bền | 01-L15/L41/L88 | GAP |
| Vừa | Ledger lần thử, mô hình chi phí | 01-L34/L90/L43 | MỘT PHẦN: events.log |
| Vừa | Code SHA + GPU + precision trong mỗi dòng kết quả | 01-L69/L23 | MỘT PHẦN: PROV có device, dtype, fisher_ctx/scale |
| Vừa | Registry + overlay + nhãn post-hoc (kcal, gptqnoact, -rtx) | 02-L40–L46/L51 | GAP |
| Vừa | Hồ sơ sống: hypotheses, negative_results, claim_sheet | 02-L17/L50/L53 | GAP |
| ĐÃ CÓ | Tầng GPU + grant + offline dataset dùng chung, guard GPU, stall 10 phút, release đóng băng, ban tài khoản không có GPU | 01 nhóm 1–2 | ĐÃ CÓ (LESSONS A14–A21) |

## Mục lục `src/` (nguyên văn, ẩn danh)

**Vận hành / điều phối**
- `AGENTS.md`: luật cho agent (bằng chứng, self-triggers, D36–D38).
- `READ_ME_FIRST.md`, `README_REPRO.md`: thứ tự đọc và cách tái lập.
- `research/reports/ENGINEERING_LESSONS.md`: bảng lỗi → quy tắc.
- `research/reports/CHIEN_LUOC_CHIA_VIEC.md`: chiến lược chia việc giữa CPU, GPU và agent.
- `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md`, `HUONG_DAN_L4x4.md`: tối ưu và hướng dẫn L4×4.
- `research/handoff_v4/07_HA_TANG_VA_QUY_TAC.md`: hạ tầng và quy tắc.
- `research/handoff_v4/tools/{kag.sh,collect.sh}`: wrapper token và thu output.
- `handoff/archive_*/PDF2_Engineering_Operations_Lessons.md`: 3 phiên bản (bản 2026-12-02 mới nhất).
- `handoff/Process/{OPERATING_GUIDE.md,RESOURCE_LEDGER.md,MANIFEST.md}` và `build_ledger*.py`, `build_manifest.py`, `fetch_feature_bank.py`: runbook, sổ tài nguyên, manifest sha256, mẫu tải dataset dùng chung.
- `handoff/ENVIRONMENT_UPDATE_2026-11-29.md`: thay đổi môi trường container.
- `ke_hoach/VONG_TU_DONG_01_12.md`: vòng tự động: quy tắc dừng và quy tắc quyết định viết sẵn.
- `research/sched/*.py` + tests + `gpu_ledger.jsonl`:
    - `accounts.py`, `costs.py`: tài khoản và mô hình chi phí.
    - `sources.py`, `plan.py`: nguồn dữ liệu và lập kế hoạch.
    - `gpu_dispatch.py`: dispatcher theo tầng.
    - `orchestrate.py`: orchestrator CPU.
    - `gpu_ledger.jsonl`: ledger thật của 30+ phiên GPU.
- `research/sched/waves/{consolidate.sh,import_*.py}`, `research/merge_remote_runs.py`: gộp idempotent theo khoá.
- `kaggle/gpu_guard.py`, `kaggle/gpu_probe/`: guard và probe phần cứng.
- `kaggle/cpu/build_cpu.py`: runner CPU, gồm:
    - `code_identity()`, peak RSS, `oom_suspect`, heartbeat;
    - `OMP = vCPU // (lanes×ipar)`.
- `kaggle/l4x4/*.py`: runner 4 GPU.
    - `launcher.py`: probe, pre-read, respawn, kill khi heartbeat im.
    - `worker.py`: hàng đợi bằng `os.rename`, OOM backoff.
    - `common.py`: hàm dùng chung.
    - `monitor.py`, `build*.py`: theo dõi phiên và dựng kernel.
    - `task_extract.py`: dò batch 97%, precision ladder.
    - Test cục bộ không cần GPU.
- `kaggle/g4_nclt/build_collect.py`: kernel collector tránh HTTP 429 và output bị cắt.
- `kaggle/v9_sota/v9s_recover.py`: dựng lại input bị mất.
- `hmmloc/exp/par.py` + `tests/test_par.py`: process pool chịu OOM, kết quả giống hệt từng bit.
- `automation/*.py`: `gpu_watch` (đọc log khi kernel đang chạy), `kaggle_run`, `poll_pull`, `make_meta`, `build_nb`, `md2pdf_chrome`.
- `research/data/G1_NEW_DATA.md`: ghi nhận lỗi 400 khi bật internet cùng grant competition.

**Phương pháp nghiên cứu**
- `research/PROTOCOL.md`: protocol khoá theo commit, có addenda, errata, quy tắc GO/NI.
- `research/{HYPOTHESES,ISSUES,DECISIONS,NOVELTY,STATE,MASTER_PLAN}.md`: định dạng hồ sơ sống.
- `research/final/{01,05,06,07,08,09,10,11}_*.md`:
    - audit nghiên cứu;
    - chương thống kê;
    - related work và novelty;
    - failure analysis;
    - outline paper;
    - claim–evidence matrix;
    - roadmap.
- `research/reports/{PHASE_A_AUDIT,PHASE_A_STATISTICAL_AUDIT,PHASE_A_HYPOTHESIS_REVIEW,HOLM,E37_OFFLINE_RECOUNT,W8_BASELINES_SURVEY,W9_ABLATION,R3_SYNTH}.md`: các mẫu audit, Holm, W/T/L, khảo sát baseline, ablation ladder, synthetic oracle.
- `research/reports/KE_HOACH_THUC_THI_v1.1_BO_SUNG.md`: calib matrix, chặn truy cập test bằng code, bảng rủi ro.
- `research/stats_holm.py`, `research/audit/{stats_w1,family_contrasts,current_view,h27_regime,v8_d4_law}.py`: Holm, DL + bootstrap cụm, tương phản theo họ, current view từ registry, LODO regime.
- `research/registry_current_schema_sample.jsonl`: 3 dòng mẫu schema của registry.
- `ke_hoach/{README,KE_HOACH_V10,V11,V12}.md`: mẫu plan wave và bảng rủi ro reviewer.
- `handoff/HANDOFF_V10.md`, `handoff/archive_2026-12-06/HANDOFF_V9.md` (§0.3: 10 bài học vận hành bắt buộc), `handoff/archive_2026-12-02/{PDF3_Handoff,PDF4_Next_Directions}.md`: mẫu handoff.
- `research/handoff_v4/{00_HUONG_DAN_DOC,05_SUY_LUAN,06_VAN_DE_MO_VA_DE_XUAT}.md`: prompt và thứ tự đọc, regime map, bảng việc mở có chi phí.
- `CCBF_methodology.md`, `HANDOFF_CCBF.md`:
    - kiểm tiền đề trước khi chạy lớn;
    - bảng "mỗi thành phần trả tiền";
    - phán quyết trung thực.

**Không copy, có chủ ý:**
- `research/pilots|runs|logs|fallback`: dữ liệu thô của HMM.
- `research/sched/waves/jobs_*.txt`, `plan_*.json`: danh sách job của HMM.
- `research/dispatch_e18_wave.py`: bản cũ, hardcode tài khoản.
- Code khoa học `hmmloc/*` trừ `exp/par.py`.
- `research/FINDINGS.md`: kết quả khoa học VPR; bài học phương pháp trong đó đã rút vào 02.
