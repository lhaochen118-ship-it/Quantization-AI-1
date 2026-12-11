# PDF 3 — Handoff (bàn giao v6 cho khung chat / phiên mới)

**Đề tài:** HMM-Core Localization — định vị thị giác cho robot từ chuỗi ảnh một camera, HMM làm lõi suy luận.
**Ngày:** 02/12/2026. **Theo:** Operations Plan v1.3 §7.2. **Nhánh duy nhất để làm tiếp:** `hmm-core-localization`.
**Bản trước:** v5 → `handoff/archive_2026-12-01/`; v4 → `handoff/archive_2026-11-29/`.
**Đọc kèm:** PDF 1 (findings, hình), PDF 2 (kỹ thuật, vận hành, lỗi A01–A72), PDF 4 (hướng tiếp, đánh giá venue).

---

## 1. Một trang: dự án đang ở đâu

- **Phương pháp cuối (D34, D35): H35v4.** Stacking 10 họ HMM được chọn trên calibration, chặn M0 (không tệ hơn ảnh đơn),
  có họ **V1** (bằng chứng cạnh: thay đổi ngoại hình giữa hai frame liên tiếp là quan sát của *chuyển tiếp*). Tuỳ chọn độ trễ:
  **T2** (cam kết khi đủ chắc chắn, làm mịn fixed-lag chính xác) hoặc **T3/T2 có cổng** (H48). Nhiều descriptor: **U1 có cổng** (H46).
- **Bằng chứng (mọi số có run_id trong `research/registry/runs.jsonl`):**
  - dev 126 ô / 21 dataset: hơn ảnh đơn **+0,143 R@1** [+0,116; +0,169], 20/21 dataset dương, không dataset âm (F45, W9);
  - **ba tập xác nhận chưa từng thấy, khoá trước:** v3 (28 ô, gồm dataset mới nuScenes: C3 đạt, H44, H46 đạt — F52), v4
    (17 ô: **+0,189** [+0,066; +0,312], tốt hơn ảnh đơn trên 17/17 ô — F49), v5 (H48 đạt — F54);
  - **hơn 4 baseline chuỗi tái hiện trên cùng ô / cùng khối test (F46):** HVPR +0,208, Doan ICCV'19 HMM +0,116, backend CaseVPR
    +0,086, MPF +0,034 (MPF dùng 3–6 descriptor, ours 1); tái lập trên v4 (+0,249 / +0,105 / +0,083);
  - **thời gian thực trên 1 lõi CPU** (E55, F47); **cần ít nhãn calibration**: 25 % chuỗi = kết quả đầy đủ (E57, F55).
- **Kết quả âm báo cáo như đã thực hiện:** H40 (U1 không cổng), H41 (trễ cố định), H43 / H45 (tập conformal nhỏ, bỏ phiếu
  trắng), H47 (T3 không cổng), pilot X2 / X3 / X3b / X4 / C3 / U3 / W1, E56 (V1 trên U1 = 0).
- **Định vị (`research/final/11_NOVELTY_V1_T2.md`):** V1 và T2 là cải tiến tăng dần, không phải nguyên lý mới (gần nhất: TRAIL
  ECCV 2026, Xu et al. RA-L 2021, Newson & Krumm 2009). Đóng góp mạnh nhất: phương pháp tổng hợp + **giao thức đánh giá
  đăng ký trước** (ba tập xác nhận, bốn baseline cùng ô, ablation, thời gian chạy).
- **Đánh giá venue (PDF 4 §1):** đủ chất lượng RA-L / IROS / ICRA; **chưa** đủ A\* thị giác (CVPR/ICCV/ECCV) hay T-RO/RSS.

## 2. Phase và gate

| Gate | Trạng thái | Bằng chứng | Cần |
|---|---|---|---|
| G0 tính đúng | ✅ | `tests/test_hmm_core.py`, `test_forward_bitwise.py`, `test_e52.py`, `test_e53_core.py`, `test_b1{2,3,4,5}_*.py` | — |
| G1 tin cậy benchmark | ✅ | F24; R0: E53 tái lập E52 trên 153/153 ô | — |
| G2 khả thi HMM | ✅ [V] | F35, F40, F45, F49, F52 | Người dùng chốt |
| G4 nguyên nhân gốc | ✅ [S] | F31, F32 (emission là nút thắt) | Người dùng chốt |
| G5 phương pháp cuối | ✅ **H35v4 + T2** (D34, D35) | F45–F55 | **Người dùng chốt** |
| G6 công bố | chưa | dàn ý v2 `research/final/08_PAPER_OUTLINE.md`, hình `research/final/figures/` | Người dùng duyệt |

## 3. Giao thức và giả thuyết (`research/PROTOCOL.md`)

| Protocol | Thí nghiệm | Giả thuyết → kết luận | Báo cáo |
|---|---|---|---|
| v3 (30/11) | E52 | H35 đạt (phương pháp trước) | `W3_STATS_E52.md` |
| v4 (01/12) | E53 (V1, U1, T1/T2, S1–S3) | **H39 đạt, H42 đạt, H44 đạt**, C3 đạt; H40, H41, H43, H45 không | `E53_STATS.md` |
| v4 addendum A1 | E53 | **H46 đạt** (U1 có cổng) | `E53_STATS.md` |
| v5 (01/12) | E54 (T3) | H47 không đạt | `E54_STATS.md` |
| v5 addendum B1 | E53 trên v4 | **C4, C4b đạt** | `E53_STATS.md` |
| v5 addendum C1 | E54 trên v5 | **H48 đạt** (T3/T2 có cổng; nhỏ) | `E54_STATS.md` |
| khám phá | E55 thời gian, E56 U1+V1, E57 lượng calibration, W8 baseline, W9 ablation | F46, F47, F53, F55 | `W8_COMPARE.md`, `W9_ABLATION.md`, `E56_U1V1.md`, `E57_CALFRAC.md` |

**Tập xác nhận đã dùng hết:** Oxford 43/43 traversal (alt, alt2, alt3, alt4, alt5), Boreas 0–29, NCLT, St Lucia. Mọi kiểm định
đăng ký trước mới cần **dữ liệu mới** (PDF 4 §4).

## 4. Quyết định mới (`research/DECISIONS.md` D25–D35)

| Mã | Nội dung |
|---|---|
| D25, D28, D29 | 19 tài khoản Kaggle; luôn chọn phương án nhanh hơn khi kết quả như nhau; 95 phiên CPU + 38 phiên L4x4 cùng lúc |
| D26 | CPU job nặng chạy trên VM của phiên L4x4 (48 vCPU, 189 GB) |
| D27 | Tập xác nhận v3 có nuScenes (bos + sg-one) |
| D30, D31 | W7 pilot + W8 baseline bằng agent phụ; lưới baseline đủ rộng (pick ở giữa lưới), chọn trên calibration |
| D32 | Vòng tự động đêm 01/12: pilot calibration với luật quyết định viết trước; chỉ cái qua mới được kiểm định đăng ký trước |
| D33 | Phiên chậm được chạy bản sao trên L4, lấy bản xong trước (không bao giờ nhập cả hai) |
| **D34** | **Phương pháp cuối H35v4 + T2; đa descriptor: U1 có cổng; danh sách không áp dụng** |
| **D35** | **Tuỳ chọn độ trễ T3/T2 có cổng (H48); dữ liệu Oxford cho xác nhận đã hết** |

## 5. Vị trí dữ liệu, code và artifact

| Loại | Vị trí |
|---|---|
| Code lõi | `hmmloc/` — `hmm.py` (forward, `step_hook`, `kt_vals`), `smooth.py` (fixed-lag chính xác), `edge.py` (V1), `fuse.py` (U1), `conformal.py` (S, T2), `select.py` (chọn / stacking) |
| Thí nghiệm mới | `hmmloc/exp/e53_v4.py` (E53; `u1v1` = E56; tham số thứ 4 `cf<f>` = E57), `e54_t3.py`, `e55_runtime.py`, `w7_pilots.py` (x1, c3, u3, w1, x3, x3b, t3, x4), `w7_x2.py`, baseline `b12_seqnet.py`, `b13_mpf.py`, `b14_doan.py`, `b15_casevpr.py` |
| Registry | `research/registry/runs.jsonl` (1 797 dòng), `research/runs/<run_id>/` (metrics.json; `blockstats.npz`, `frames.npz` gitignored — chỉ ở container và output kernel Kaggle) |
| Báo cáo sinh tự động | `research/reports/` — `E53_STATS.md/.json`, `E53_TABLES.md`, `E54_STATS.md`, `W8_COMPARE.md`, `W9_ABLATION.md`, `W7_PILOTS.md`, `W7_PILOTS_2.md`, `E56_U1V1.md`, `E57_CALFRAC.md` |
| Script phân tích | `research/audit/` — `stats_e53.py`, `stats_e54.py`, `stats_e56.py`, `stats_e57.py`, `w8_compare.py`, `w9_ablation.py`, `e53_tables.py`, `w7_summary.py`, `w7b_summary.py`, `paper_figures.py` |
| Hình bài báo | `research/final/figures/` (`fig_w8_forest`, `fig_delay_curves`, `fig_runtime`, .png + .pdf) |
| Bài báo | `research/final/08_PAPER_OUTLINE.md` (v2 ở cuối), `11_NOVELTY_V1_T2.md` |
| Báo cáo tiếng Việt | `ke_hoach/BAO_CAO_KET_QUA_W6_W10.md` (tổng hợp), `ke_hoach/VONG_TU_DONG_01_12.md` (nhật ký vòng tự động), `ke_hoach/KE_HOACH_TRIEN_KHAI_W6_W9.md`, `ke_hoach/KE_HOACH_PHAT_TRIEN_V3.md` |
| Lập lịch Kaggle | `research/sched/` (`plan.py`, `orchestrate.py`, `costs.py`, `sources.py`), danh sách job từng đợt `research/sched/waves/jobs_w*.txt`, nhập kết quả `waves/consolidate.sh` → `import_worktree.py` |
| Runner Kaggle | `kaggle/cpu/build_cpu.py` (`--l4` = VM L4x4; registry rỗng, A71), `kaggle/l4x4/` (trích descriptor GPU) |
| Feature bank | Kaggle (`handoff/Process/OPERATING_GUIDE.md` §2) + nuScenes `acc21/hmm-k15-nusc` (public) |

## 6. Đợt đã chạy 01–02/12 (tất cả đã nhập, không còn kernel nào chạy)

| Đợt | Nội dung | Run |
|---|---|---|
| W6a, W6a2, W6b (+W6b2) | E53 dev 173 ô + xác nhận v3 28 ô | F45, F52 |
| W7a/b, W7x/y/z/w | pilot X1, C3, U3, W1, X2, X3, T3, X4, X3b | `W7_PILOTS*.md` |
| W8b–W8g | baseline B12–B15 (dev 152 ô + xác nhận v4) | F46 |
| W10, W11, W13 | E54 (H47), E53 trên v4 (C4), E54 trên v5 (H48) | F49, F50, F54 |
| W12b, W14 | E56 (U1+V1), E57 (lượng calibration) | F53, F55 |
| cục bộ | E55 thời gian chạy | F47 |

## 7. Blocker và điều kiện cho phiên mới

| # | Blocker | Ai |
|---|---|---|
| B1 | Token Kaggle không chuyển sang container mới: cần `$SP/secrets/accounts.tsv` (`username<TAB>token`, chmod 600). **Khuyến nghị đổi (rotate) 19 token** — chúng đã được dán trong chat | Người dùng |
| B2 | Feature bank ~19 GB + nuScenes phải tải lại (`handoff/Process/fetch_feature_bank.py`) | Agent |
| B3 | `blockstats.npz` / `frames.npz` gitignored: muốn chạy lại `stats_e53.py`, `w8_compare.py`, `paper_figures.py` cần tải lại output kernel Kaggle (slug trong `research/sched/observed.jsonl`) hoặc chạy lại ô | Agent |
| B4 | Hết dữ liệu xác nhận Oxford: kiểm định mới cần dữ liệu mới (PDF 4 §4) | Người dùng + agent |
| B5 | Chốt G5 (D34/D35), duyệt hướng ở PDF 4, duyệt công bố | Người dùng |

## 8. Ba task tiếp theo (đề xuất; chi tiết PDF 4)

1. **Viết bài 1 (RA-L / IROS / ICRA)** từ dàn ý v2 + 3 hình đã có; claim theo `11_NOVELTY_V1_T2.md` (không claim nguyên lý mới).
2. **Nâng lên A\*** (PDF 4 §2): so sánh với SOTA dựa trên ảnh đầy đủ (CaseVPR đầy đủ, TRAIL, JIST) trên GPU L4; chuyển giao
   không nhãn (zero-label) giữa dataset; triển khai robot / bộ dữ liệu mới làm tập xác nhận v6.
3. **Dữ liệu mới cho xác nhận:** nuScenes vùng khác, Oxford Radar RobotCar, 4Seasons tuyến khác, hoặc thu thập riêng.

## 9. Cách resume

```bash
git fetch origin hmm-core-localization && git checkout hmm-core-localization && git fetch --unshallow || true
pip install -r requirements.txt
python3 tests/test_hmm_core.py && python3 research/sched/test_sched.py && python3 tests/test_b14_doan.py
export SP=<scratchpad>; export HMMLOC_FB=$SP/fb
python3 handoff/Process/fetch_feature_bank.py                    # ~19 GB
# tái lập một ô E53 (kỳ vọng single 0.4130, H35v4 0.5401 / NLL 3.4501; run 20261201-1019):
python3 -m hmmloc.exp.e53_v4 4s3 netvlad 0
# token -> $SP/secrets/accounts.tsv ; kag.sh: research/handoff_v4/tools/kag.sh (đọc token từ file, không in)
# một đợt Kaggle: plan.py <jobs> <plan.json> --eps 0 --l4 --accounts ... ; orchestrate.py <plan.json> $SP/orch --wave <w> --kag $SP/kag.sh
#   (một worktree mỗi đợt; nhập bằng research/sched/waves/consolidate.sh <w>)
```

Chạy thử cục bộ phải không ghi vào registry chung: dùng wrapper chuyển `hmmloc.exp.common.ROOT/REG` sang thư mục tạm (mẫu
trong PDF 2 §7).

## 10. Dọn dẹp (§7.1)

- Bộ v5 chuyển nguyên vẹn vào `handoff/archive_2026-12-01/`; v4 ở `archive_2026-11-29/`. Không xoá registry, run, log, job list.
- Không có token, feature bank hay ảnh trong repo. Kernel Kaggle trùng (A70) đã xoá; worktree tạm ở scratchpad không cần giữ.
