# Bàn giao v9 — HMM-Core Localization (04/12/2026, chiều)

**Một file thay bộ PDF1–4 (Ops Plan §7.2).**

| Phần | Thay cho | Nội dung |
|---|---|---|
| Phần 1 | PDF1 | Khoa học |
| Phần 2 | PDF2 | Kỹ thuật và vận hành |
| Phần 3 | PDF3 | Trạng thái và resume |
| Phần 4 | PDF4 | Đánh giá A\* và hướng mới |

- Thay cho bàn giao v8 (giữ nguyên ở `handoff/archive_2026-12-04/`). Bản này đóng các việc dở của v8: C7 ĐẠT (PROTOCOL v8 trọn vẹn), V9-4 bước 2 và V9-2 đủ ô, sVPR 20/20 ô, UniPR-3D 15/18 ô, V9-9 đo thời gian GPU; cùng các bài học vận hành A92–A93. Phần 0 dưới đây là phần MỚI; Phần 1, 2, 4 giữ từ v8 (số liệu đã cập nhật ở chỗ có ghi chú v9).
- Báo cáo đợt V9 (tiếng Việt): `ke_hoach/BAO_CAO_V9.md`.
- Nhánh duy nhất: `hmm-core-localization`.
- **Nguồn số liệu:** mọi số lấy từ `research/registry/runs.jsonl` (có run_id) hoặc từ F-ID trong
  `research/FINDINGS.md` (F01–F68). Chi tiết lỗi vận hành: `research/ISSUES.md` (A01–A88). Quyết định:
  `research/DECISIONS.md` (D01–D44). Giao thức: `research/PROTOCOL.md` (v1–v8).

**Mức bằng chứng:**
- [V]: tập xác nhận khoá trước, chưa từng thấy.
- [S]: ô dev, CI bootstrap theo cụm.
- [P]: pilot, chỉ dùng calibration.
- [H]: giả thuyết.
- [L]: tài liệu.

---

# Phần 0 — MỚI trong v9 (đọc trước)

## 0.1 Kết quả mới

| Việc | Kết quả | Nguồn |
|---|---|---|
| **C7 (PROTOCOL v8, G4 NCLT)** | **ĐẠT**: 4/4 ô chính dương, cận dưới một phía 95 % > −0,005. netvlad +0,2338 [+0,1937; +0,2689]; salad +0,0082 [+0,0060; +0,0104]; **megaloc +0,0059 [+0,0034; +0,0091]**; casenet +0,0172 [+0,0140; +0,0208]. Cùng H53 → PROTOCOL v8 đạt trọn. G4 = tập xác nhận thứ 8, tập đầu tiên ngoài Boreas | `research/reports/V8_STATS.md`, F68b, D44 |
| V9-4 bước 2 | Đủ 22/22 ô. **NO-GO giữ nguyên**: Δ > 0 trên 9 ô (cần ≥ 18), ô tệ nhất −0,0333. 13 ô boreas:all: Δ từ −0,0037 đến +0,0004 | `research/reports/V9_4_MULTIMAP.md` |
| V9-2 | Ô boreas:g1 caseseq: ảnh đơn 0,994, H35v4 0,999 (mô tả). H52 NO-GO không đổi | `V9_2_CASESEQ.md` dòng boreas:g1 |
| V9-7 sVPR | E53 trên svpr1 đủ 20/20 ô trong registry. **Chưa** chạy lại `research/audit/v9_sota_compare.py` (cần file dec_*.npz của các job GPU, tải bằng `kernels output --file-pattern`) | registry |
| V9-7 UniPR-3D | E53 unipr1: 15/18 ô (thiếu cmu, cmu-q3, cmu-q6: GPU un-cmu đã COMPLETE, stage 3 đang/ sẽ chạy). un-nord-b (cửa sổ e2e nord-tw@2,3) đang chạy trên T4 (rơi xuống tầng 3 sau 3+3 lần RTX/L4 thất bại) | `$SP/v9s/` |
| V9-9 | RTX PRO 6000, 1 frame/lần gọi, bf16 (§0.2) | `research/pilots/out_v9/timing/timing_rtx.json` |

## 0.2 V9-9: thời gian GPU (RTX PRO 6000 Blackwell, median ms/frame, batch 1)

| descriptor | dim | ms/frame | GFLOPs/frame |
|---|---|---|---|
| netvlad | 4096 | 1,90 | 63 |
| mixvpr | 4096 | 2,23 | 17 |
| cosplace | 2048 | 2,43 | 18 |
| dinov2 | 1536 | 5,49 | 101 |
| salad | 8448 | 6,22 | 102 |
| megaloc | 8448 | 6,89 | 102 |
| **CaseVPR** (fp32 như G2): token của frame mới 12,82 + CaseNet cửa sổ 5 frame 0,35 | 10752 | **13,17** | 112 |

- Giải mã JPEG 1440×1080 + resize trên CPU: 14,9 ms/frame (AMD EPYC, 24 luồng; không tính ở trên).
- HMM (E55, CPU 1 lõi): 5,3 ms/frame ở 5 000 nút. → netvlad + HMM ≈ 7 ms so với CaseVPR 13 ms, và cùng descriptor HMM vẫn thắng (F57–F59, F68).
- Lần đo 1 (`timing_rtx_run1.json`) và lần 2 khớp trong ±2 %.
- Việc còn lại: sinh lại bảng Pareto (`research/audit/v9_pareto.py` chưa đọc timing_rtx.json — cần thêm 1 bảng).

## 0.3 Bài học vận hành (bắt buộc đọc)

1. **A92 — treo vì OOM.** Pool fork 48 worker: một worker bị OOM-kill thì `multiprocessing.Pool` chờ mãi, không in gì. Đã sửa (605c7cb): `hmmloc/exp/par.py` phát hiện worker chết, chạy lại phần còn lại với ½ số worker (bit-identical, `tests/test_par.py`); worker `oom_score_adj=1000`; runner giới hạn ipar ≤ vCPU và in heartbeat 10 phút. Sau sửa: mỗi ô boreas:all 21–27 phút (trước: treo > 9 h).
2. **Kernel COMPLETE ≠ job thành công.** Runner CPU luôn kết thúc COMPLETE; luôn kiểm `cpu_manifest.json` rc của từng job khi nhập.
3. **So nguồn trước khi đẩy lại.** Lần chạy lại casenet thiếu 2 dataset (`g2-casenet-boreas*`) → lỗi ngay. Khi tái tạo một kernel, lấy dataset_sources/ALIASES từ kernel gốc (`kernels pull -m`) và so tự động.
4. **Quota GPU Kaggle: 30 h / tuần / tài khoản.** acc21 và acc30 đã chạm (04/12). Không nhân bản GPU "phòng hờ"; chỉ nhân bản khi thật sự chậm.
5. **Scratchpad mất khi đổi container** (lần này nó còn sau restart worker, nhưng không chắc). Dữ liệu chỉ có trong scratchpad phải khôi phục từ Kaggle: specs V9-7 bằng `kaggle/v9_sota/v9s_recover.py` (dựng lại byte-identical từ kernel đã chạy, kiểm bằng rebuild un-nord-a); `blockstats.npz` của ô E53 tải lại bằng `kernels output --file-pattern '.*blockstats.npz$'`; meta G4 tải từ dataset `nclt-vpr-dump-g4*` (`dump/meta/*.npz`).
6. **Kaggle tự giải nén tar tải lên dataset** (`casevpr_min.tar` → thư mục `casevpr_min/`).
7. **Tải 3,7 GB từ Hugging Face có thể bị cắt** → SHA-256 chặn đúng; chỉ cần đẩy lại kernel asset.
8. **Container restart giết mọi tiến trình cục bộ** (dispatcher, orchestrator). Chạy lại đúng lệnh cũ = resume từ file trạng thái.
9. **Bộ kiểm an toàn** của Claude Code chặn huỷ phiên Kaggle (cần người dùng cho phép trong chat) và chặn `rm -rf` dưới `/` (cần hộp xác nhận; phiên cloud có thể không hiện → bỏ qua, vô hại).
10. Script báo cáo cũ (`research/audit/v9_caseseq.py report`, có thể cả `v9_sota_compare.py`) cần dữ liệu scratchpad cũ: KHÔNG chạy đè báo cáo đã commit nếu thiếu dữ liệu; sửa tay dòng mới hoặc tải lại dữ liệu trước.

## 0.4 Việc còn dở (theo thứ tự)

1. **UniPR-3D:** chờ stage 3 của un-cmu (3 ô cmu) và GPU un-nord-b (T4, `acc16/w9f5-un-nord-b-t42`). Nếu container mới: `python3 -m research.sched.gpu_dispatch run --state $SP/v9s/gd_un_<job>.json ...` (lệnh đầy đủ ở `$SP/v9s/chain_one.sh`) hoặc kiểm trực tiếp trạng thái kernel; stage 3: `kaggle/v9_sota/v9s_stage3.py plan <job> <winner> <plan.json>` rồi `research/sched/orchestrate.py`. Nhập: `research/merge_remote_runs.py`. un-rck và bản tách un-rc/un-kitti đều đã chạy: hai bản cho kết quả giống nhau; giữ một dòng mỗi ô.
2. **V9-7 bảng so sánh:** tải dec_*/manifest/valid/run.json của các job GPU sv-*/un-* (`--file-pattern`) vào `<gdir>/<method>/<job>/`, chạy `research/audit/v9_sota_compare.py`, cập nhật F66 và `V9_7_SOTA.md`.
3. **V9-9:** thêm bảng timing vào `research/audit/v9_pareto.py` → `V9_9_PARETO.md`.
4. Viết bài 1 (RA-L / ICRA / IROS) và bản T-RO: F57–F60, F66, F68, F68b.
5. V10 (cần người dùng duyệt) — §4.4.

**Hiệu quả việc tách un-rck (người dùng hỏi):** có hiệu quả. un-rck gốc (rc + kitti nối tiếp, 1 GPU): 118,5 phút, đẩy 09:07. Bản tách chạy song song trên 2 GPU, đẩy 09:15: un-kitti 61,1 phút, un-rc 69,5 phút → xong khoảng 10:25 thay vì 11:06, nhanh hơn ~40 phút (−41 % wall) với kết quả giống hệt (`research/sched/gpu_ledger.jsonl`). Việc nhân bản 13 ô V9-4 bị bỏ vì các ô gốc chỉ mất ~25 phút và quota GPU đã chạm — không tốn gì.

**Token:** `$SP/secrets/accounts.tsv` (20 tài khoản, tên đúng `acc27`). Nên đổi toàn bộ token vì đã dán vào chat.

---

# Phần 1 — Khoa học

## 1.1 Một trang

**Đề tài.** Định vị thị giác (VPR) từ chuỗi ảnh một camera. Lõi suy luận là một HMM trên đồ thị bản đồ.

1. **Phương pháp cuối: H35v4** (D34, D35).
   - Stacking 10 họ HMM; trọng số chọn trên calibration bằng cross-fit.
   - Chặn M0: không bao giờ tệ hơn ảnh đơn.
   - Thành phần: V1 (bằng chứng cạnh), T2 (cam kết thích nghi); tuỳ chọn T3/T2 có cổng và U1 có cổng (nhiều descriptor).
   - Thời gian thực trên 1 lõi CPU: 5 ms/frame ở 5 000 nút (F47).
   - 25 % số chuỗi calibration là đủ (F55).
2. **Dev, 126 ô / 21 dataset [S].**
   - Hơn ảnh đơn **+0,143 R@1** [+0,116; +0,169].
   - 20/21 dataset dương, không dataset nào âm (F45).
3. **8 tập xác nhận khoá trước, chưa từng thấy [V].**
   - Các tập: E49, xác nhận v2, v3 (gồm nuScenes), v4 (+0,189; 17/17 ô), v5.
   - **G1:** Boreas 2024–25, 3–4 năm sau bản đồ, có tuyết.
   - **G3:** đêm và hoàng hôn, 2 tuyến mới, tuyết và nắng.
   - **G4 (ngoài Boreas):** 10 phiên NCLT chưa dùng (Segway, khuôn viên, tháng 1–11/2012). C7 ĐẠT (v9, F68b).
   - Nguồn: F35, F40, F49, F52, F54, F58, F59, F68.
4. **Cùng descriptor, HMM thắng mô hình chuỗi học end-to-end SOTA (CaseVPR).** So sánh: H35v4 trên descriptor CaseNet
   của chính CaseVPR, với CaseVPR end-to-end (cấu hình hiệu chỉnh trên calibration).

   | Tập | ΔR@1 [KTC 95 %] | Ghi chú | Nguồn |
   |---|---|---|---|
   | Ô đã thấy, 17 dataset | **+0,020** [+0,012; +0,027] | — | F57 |
   | G1 | **+0,0029** [+0,0019; +0,0040] | lỗi 0,11 % so với 0,41 % (−73 %) | F58 |
   | G3, gộp 4 tập | **+0,0196** [+0,0061; +0,0331] | ban đêm +0,034: 0,995 so với 0,961 (lỗi −87 %) | F59 |
   | **G4 (NCLT, ngoài Boreas)** | **+0,0143** [+0,0123; +0,0163] | 10 chuỗi kiểm tra là đơn vị bootstrap; lỗi −22 % | F68 |
   | Gộp DL 6 tập chưa từng thấy (mô tả) | +0,0146 [+0,0072; +0,0221] | G1, 4 tập G3, G4 | F68 |

   Với descriptor của ta, CaseVPR hơn HMM −0,032; khoảng chênh này hoàn toàn do descriptor.
5. **Ban đêm, descriptor mạnh [V]** (G3, tập g3n):

   | Descriptor | Ảnh đơn | H35v4 |
   |---|---|---|
   | SALAD | 0,816 | 0,985 |
   | MegaLoc | 0,829 | 0,992 |
   | CaseNet | 0,854 | 0,995 |

6. **Hơn 4 baseline chuỗi, tái hiện trên cùng ô (F46).**
   - HVPR +0,208; HMM của Doan (ICCV'19) +0,116; backend CaseVPR +0,086; MPF +0,034.
   - Kết quả lặp lại trên v4.
   - **V9-7 (F66): cùng frame descriptor, hơn SOTA chuỗi end-to-end đã công bố (cấu hình chọn trên calibration):**
     JIST +0,143 [+0,074; +0,211], SeqVLAD +0,136 [+0,076; +0,195], sVPR +0,151 (12/20 ô, một phần).
   - **V9-1 (F60): cấu trúc thắng mô hình học khi cùng dữ liệu:** H35v4 ≥ mô hình chuỗi học tốt nhất (SeqNet,
     transformer; huấn luyện trên đúng các chuỗi calibration) trên 18/19 dataset, hơn trung bình +0,116.
7. **Cơ chế.**
   - Nút thắt là bằng chứng phụ thuộc theo thời gian. Oracle 2×2: emission độc lập xoá 83–99 % lỗi (F32).
   - Điều này đúng cả với descriptor mạnh (D3: 79–100 %; F56).
   - Lý thuyết T1, β∞ = (1−ρ̂)/(1+ρ̂), dự đoán tempering tối ưu trên 7/9 dataset (F31).
8. **Kết quả âm (báo như đã chạy).**
   - Cả 3 luận đề V8 thất bại ở pilot (§1.5).
   - Hình học có cổng P10: NO-GO.
   - V9: không thành phần mới nào qua cổng khoá trước. V9-1 NO-GO (lợi thế không tăng theo dịch chuyển, ρ −0,20);
     V9-2 NO-GO; V9-3 STOP; V9-4 bước 2 NO-GO; V9-5 không đủ điều kiện; V9-6 STOP (F60–F65).
   - Danh sách đầy đủ ở §1.5.

## 1.2 Lõi HMM và các cơ chế quanh nó

| Vị trí | Cơ chế | Vai trò | Bằng chứng |
|---|---|---|---|
| Trạng thái | Node bản đồ theo mét; tuỳ chọn vận tốc ẩn K bin; null ngoài bản đồ | Xe đang ở đâu | F07, F26 |
| Emission | softmax-τ của độ tương đồng, tempering β | Biến ảnh thành likelihood | T1: β∞ = (1−ρ)/(1+ρ) (F31) |
| Emission | AR(1) whitening; HUB (hubness) | Sửa phụ thuộc giữa frame và nút hub | H36 đạt; H37 không (chỉ có ích trong stack) |
| Emission | **U1:** conditional logit nhiều descriptor, **có cổng** theo NLL calibration | Dùng nhiều descriptor mà không bị hại | H40 không đạt → **H46 đạt** |
| Chuyển tiếp | Kernel theo mét; leak; null / thoát | Chuyển động thường, phục hồi | F35, F34 |
| Chuyển tiếp | Vận tốc ẩn: LV, IMM, IMMB, LVME; IA | Tốc độ thay đổi | F37 (chỉ IMM có ích) |
| Chuyển tiếp | **V1:** bằng chứng cạnh, Mealy HMM, λ = exp(γ·cos(Δq, r_j − r_i)) | Thay đổi ngoại hình làm chuyển tiếp | **H39 đạt** (+0,030 khi tốc độ thay đổi) |
| Chọn mô hình | Cross-fit, stacking S4 + chặn M0 (H35 → H35v4) | An toàn, hiệu chỉnh | F36, F40 |
| Suy luận | Làm mịn fixed-lag chính xác (`smooth.py`) | Đổi độ trễ lấy độ chính xác | Lag 2: +0,013 trung bình |
| Quyết định | **T2** cam kết khi độ tin cậy ≥ θ\*; **T3/T2 có cổng** | Chọn thời điểm chốt | **H42 21/21, H48 đạt** |
| Đầu ra | Tập conformal (APS); bộ phát hiện lỗi xa X1 | Biết khi nào sai | H44 đạt; X1 AUROC ≥ 0,9 |
| Bằng chứng ngoài | Hình học thưa (SuperPoint + LightGlue) lan qua bộ lọc; chọn frame theo VoI | Sửa lỗi gần | F33, F39, P9, P10 |

## 1.3 Giao thức và dữ liệu

**Quy tắc chung:**
- Calibration và test tách theo chuỗi / traversal. Siêu tham số chỉ chọn trên calibration.
- Bootstrap theo cụm; dùng khối 50 frame khi có < 10 chuỗi test. Gộp DerSimonian–Laird (DL).
- Không thua: δ = 0,005. Báo riêng chế độ nhân quả và chế độ làm mịn.
- **Mỗi giao thức khoá trước khi có kết quả.**

| Giao thức | Khoá | Câu hỏi | Tập kiểm | Kết quả |
|---|---|---|---|---|
| v1 | 27/11 | HMM hiệu chỉnh (E01–E37) | dev | HMM > ảnh đơn, > SeqSLAM |
| v2 | 30/11 (D18) | Selector v2, stacking (E38) | E49, 14 ô | H34, H26 đạt; S3 = v1 (âm) |
| v3 | D21 | AR, HUB, selector v3, H35 (E52) | xác nhận v2, 13 ô | H35, H36, H38 đạt; H37 không |
| v4 | 01/12 | E53: V1, U1, T1/T2, conformal | dev 173 ô + v3 28 ô | H39, H42, H44, H46, C3 đạt; H40, H41, H43, H45 không |
| v5 | 01/12 | E54 (T3); C4 trên v4 | v4 17 ô, v5 | C4/C4b, H48 đạt; H47 không |
| v6 | 02/12 | C5 (lặp lại); H49 (so CaseVPR) | **G1**: 12 vòng Boreas 2024–25 | đạt cả hai |
| v7 | 03/12 | C6; H50 | **G3**: 19 chuỗi, 4 tập | đạt cả hai (16/16 ô chính) |
| v7 add. B | 03/12 | Cổng của 9 pilot V9 | dev / calibration | xem §1.5, §4.3 |
| v8 | 03/12 23:35 | C7 (lặp lại ngoài Boreas); H53 (so CaseVPR) | **G4**: 15 phiên NCLT chưa dùng (5 calib / 10 test) | C7 CHƯA KẾT LUẬN (ô MegaLoc chưa xong khi người dùng dừng; 6/7 ô có kết quả); H53 đạt |

- Các bổ sung cho pilot V8: addendum D1, D2, A. Đính chính: E1, E2, v6-E1 (code WIP bit-identical, đã kiểm 28/28).

**Dataset dev (21 nhóm):**
- Nordland: đồng bộ, time-warp, nordseg.
- RobotCar Seasons v2; Extended CMU (gồm các phiên thưa); 4Seasons × 3 tuyến; MSLS cph/sf.
- Oxford RobotCar, Boreas, NCLT, St Lucia, Brisbane-Event, QUT GP/SB, KITTI, nuScenes.

**Descriptor:**
- NetVLAD, CosPlace, SALAD, MegaLoc, MixVPR, DINOv2 (naive), CaseNet (của CaseVPR).
- Descriptor chuỗi: JIST, SeqVLAD.

**Dữ liệu sạch còn lại:**
- Oxford đã dùng hết (43/43). G1, G3, G4 đã dùng.
- NCLT: còn 3 phiên bị loại vì < 50 % trên bản đồ (2012-11-04, 12-01, 2013-01-10).
- Còn chưa dùng: các tuyến Boreas khác ("Aug-06", "Jul/Aug"; `research/data/G3_NEW_DATA.md` §7), Oxford Radar RobotCar 2019,
  KITTI-360 (quay lại).

## 1.4 Findings tích cực (gộp, 01–03/12)

| # | Khẳng định | Số chính | Nguồn | Mức |
|---|---|---|---|---|
| 1 | HMM hiệu chỉnh hơn ảnh đơn gần như mọi nơi | dev +0,143 [+0,116; +0,169], 20/21 dataset dương | F35, F45 | [S] |
| 2 | Hơn SeqSLAM nhân quả | +0,052 [+0,038; +0,065]; 16/21 dataset hơn, không dataset nào thua | F35 | [S] |
| 3 | Phương pháp cuối lặp lại trên 8 tập chưa từng thấy | v4 +0,189 (17/17 ô); G1 4/4 ô chính; G3 16/16 ô chính; G4 C7 chưa kết luận (thiếu MegaLoc) | F49, F58, F59, F68 | [V] |
| 4 | Cùng descriptor, hơn CaseVPR end-to-end | +0,020 (17 dataset đã thấy); +0,0029 (G1); +0,0196 (G3), +0,034 ban đêm; **+0,0143 (G4, NCLT)** | F57–F59, F68 | [S] / [V] |
| 5 | Hơn 4 baseline chuỗi tái hiện | HVPR +0,208; Doan +0,116; backend CaseVPR +0,086; MPF +0,034 | F46 | [S] / [V] |
| 6 | Chặn M0 bảo vệ ô gần bão hoà | Oxford:alt: v1 thua (0,961 / 0,936 so với 0,980 / 0,981); H35 thì không | F36, F40 | [V] |
| 7 | Stacking tốt hơn chọn cứng | S4 − S1: NLL −0,038, R@1 +0,004 | F36, F43 | [S] / [V] |
| 8 | Bằng chứng cạnh V1 | +0,030 ở chế độ tốc độ thay đổi (H39) | F45 | [S] |
| 9 | T2 trội hơn trễ cố định | 21/21 dataset (H42) | F45 | [S] |
| 10 | T3/T2 có cổng | +0,0070 so với T2 trên v5 (H48) | F54 | [V] |
| 11 | U1 có cổng không gây hại | H46 | F52 | [V] |
| 12 | Hiệu chỉnh và conformal | độ phủ ở α = 0,1: 0,947–0,996 (v3), 0,96–0,999 (G1) | F52, F58 | [V] |
| 13 | Descriptor mạnh vẫn được lợi | SALAD +0,076; MegaLoc +0,062; NetVLAD +0,283; ô khó +0,10…+0,19; đêm G3 +0,14…+0,17 | E52 §8, F59 | [S] / [V] |
| 14 | NetVLAD + HMM ≥ SALAD / MegaLoc ảnh đơn trên dữ liệu theo tuyến | 11/33 ô | F51 | [S] |
| 15 | Lợi ích đến từ tích hợp thời gian, không phải rò rỉ | xáo frame Nordland: 0,983 → 0,125 | F23 | [S] |
| 16 | Lý thuyết T1 dự đoán β\*; ρ̂ tăng theo tốc độ frame | 7/9 dataset; H5 đạt | F31 | [S] |
| 17 | Nút thắt ở emission, kể cả với descriptor mạnh | oracle xoá 83–99 % lỗi (F32); D3: 79–100 % (F56) | F32, F56 | [S] / [P] |
| 18 | Emission AR(1) cải thiện hiệu chỉnh | NLL −0,042 [−0,057; −0,028]; R@1 không đổi | F41 | [S] |
| 19 | IMM sửa được LV | +0,032…+0,036; +0,038 ở chế độ tốc độ thay đổi | F37 | [S] |
| 20 | Hình học dẫn bởi HMM, cùng ngân sách matcher | H5 > S5 11/12 ô; VoI giữ trung vị 88 % lợi ích ở 1/3 ngân sách; P9 thắng single + hình học 6/6; P10 NetVLAD +0,019…+0,143 mọi dataset | F33, F39, F56, P10 | [S] / [P] |
| 21 | Posterior nâng 6DoF; lọc giúp phát hiện ngoài bản đồ | CMU 0,820 → 0,878; AUROC 0,988 so với 0,880 | F19, F21, F12, F26 | [S] |
| 22 | Cùng frame descriptor, HMM hơn descriptor chuỗi đã học | Nordland SeqVLAD 0,702 → 0,987 | F20, F28 | [S] |
| 23 | Thực dụng | 5 ms/frame; 25 % calibration; chuyển giao CMU ↔ RobotCar giữ 61–100 %; kernel theo mét bất biến mật độ bản đồ | F47, F55, E21, F34 | [S] |
| 24 | Tái lập được | Kaggle = cục bộ (lệch NLL 1e-7); code tăng tốc 1,3–1,8× bit-identical | F29, `tests/test_speed_exact.py` | [V] |
| 25 | Cấu trúc thắng học khi cùng dữ liệu (V9-1) | H35v4 ≥ mô hình học tốt nhất 18/19 dataset; +0,116 trung bình; +0,102 so với oracle | F60 | [S] |
| 26 | Hơn thêm 2–3 SOTA chuỗi end-to-end, cùng descriptor (V9-7) | JIST +0,143; SeqVLAD +0,136; sVPR +0,151 (12/20 ô, một phần) | F66 | [S] |
| 27 | Bản đồ thứ hai cho bằng chứng ít phụ thuộc hơn hẳn (V9-4 bước 1) | φ lỗi giữa bản đồ 0,21 so với φ theo thời gian 0,46; tỉ số 0,45 | F63 | [P] |
| 28 | T1 đúng cho descriptor chuỗi (V9-2) | ρ̂(caseseq) > ρ̂(casenet) trên 38/38 ô | F61 | [S] |

## 1.5 Findings âm, bác bỏ hoặc trung tính (đều báo như đã chạy)

| Nhóm | Kết quả | Nguồn |
|---|---|---|
| Chọn mô hình cứng | S3 = v1 (+0,0008); S3v3 cũng không hơn; lợi R@1 của H35 so với v1 chỉ +0,007 | F36, F43, F40 |
| Hình dạng lợi ích | H2 (chữ U ngược) bác bỏ; H27 (dự đoán chế độ từ calibration) bác bỏ; **D4 (luật phụ thuộc): LODO R² 0,25 < 0,5** | F30, F38, F56 |
| Chuyển động | LV đơn hại (−0,028…−0,031); IMMB (H25) không giúp; IA không có lợi độc lập | F37, F43 |
| Emission | H6b (β = 1/VIF) bác bỏ; hubness H37 không đạt; LLR không thắng softmax-τ; AR hại ở KITTI (NLL +0,268) | F31, F42, F12, F41 |
| Hình học | H31 (chống hình học sai) chỉ 25–38 %; tiêu chí VoI 5/12; **P9 NO-GO 3/6**; **P10 NO-GO** (SALAD 4s2 −0,0116, brisbane −0,0044, msls −0,0023) | F33, F39, F56, V8_PILOTS |
| Chế độ khó | KITTI quay lại: ≈ 0; C3 (reset AR) không đạt; MSLS: gain chuẩn hoá 0,08; H33: lợi ích giảm khi bản đồ thưa ×4 | F25, F26, F30, F34 |
| Thành phần v4/v5 | H40 (U1 không cổng, +0,002); H41 (lag 2 ≥ +0,02 chỉ 6/21); H43 (tập conformal nhỏ, 6/21); H45 (bỏ phiếu trắng, 2/21); H47 (T3 không cổng chỉ giúp descriptor yếu); E56 (V1 trên U1 +0,000) | F45, F50, F53 |
| Pilot W7 | X2 tự chỉnh τ/β 0/16; X3/X3b: cận rủi ro theo frame vỡ giữa các fold; X4 4/10; U3; W1 (trạng thái dưới nút) | F48 |
| **V8 luận đề I** ("quyết định như Bayes") | P1 MBR: STOP (2/10); D2 oracle chuyển họ < +0,01 trên 5/10 → BMA / switching online dừng; P2 chỉ là ghi chú lý thuyết; P3 không khả thi (cần ≈ 115 đơn vị độc lập) | F56 |
| **V8 luận đề II** ("HMM tự dạy") | P4 chiếu nuisance: không GO (4/9); P5 không chạy (thiếu nguồn P4 KITTI); P6 chuyển giao không nhãn: STOP (−0,03…−0,49); P7 độ tin cậy ẩn: STOP (+0,0004) | F56 |
| **V8 luận đề III** ("luật phụ thuộc") | D4 không đạt tiêu chí (trên) | F56 |
| Trung tính | G1: descriptor mạnh gần bão hoà (+0,003…+0,005); G3 g3p: +0,002…+0,009; 6DoF ban đêm ngưỡng chặt: không có ý nghĩa thống kê; 4 giá trị v1 cũ không tái lập (A54) | F58, F59, F19 |
| **V9** (luật khoá addendum B) | V9-1 NO-GO (ρ(margin, dịch chuyển) −0,20); V9-2 H52 NO-GO (4/17; descriptor chuỗi yếu hơn frame −0,171); V9-3 STOP (−0,027, học quá khớp); V9-4 bước 2 map-U1 NO-GO; V9-5 không đủ điều kiện (c1); V9-6 STOP (R² 0,081) | F60–F65 |
| Tính mới | V1 và T2 đã có prior art (TRAIL ECCV 2026, Xu RA-L 2021, Newson & Krumm 2009, quyết định sớm trong nhận dạng tiếng nói) | `research/final/11_NOVELTY_V1_T2.md` |

## 1.6 Ta biết gì về "vì sao" (chẩn đoán)

**Bản đồ chế độ** (normalised gain = phần khoảng trống của ảnh đơn được lấp; F30):

| Chế độ | Ví dụ | Gain chuẩn hoá | Ghi chú |
|---|---|---|---|
| Đồng bộ | Nordland, QUT-SB, St Lucia | 0,90 | gần oracle; báo riêng |
| Tốc độ thay đổi | 4Seasons, Oxford, Brisbane, NCLT, time-warp | 0,46 | IMM +0,038; V1 có ích |
| Ngoại quan đổi, tốc độ đều | CMU, RobotCar | 0,24–0,30 | — |
| Đồ thị không gian | MSLS | 0,08 | HUB nhẹ |
| Quay lại / ngoài bản đồ | KITTI | ≈ 0 | AR hại |

**Bảy chẩn đoán:**
1. **Oracle 2×2.** Thay emission bằng emission độc lập xoá 83–99 % lỗi; thay chuyển tiếp chỉ xoá −3…83 % (F32).
2. **D3.** Bằng chứng i.i.d. cùng độ chính xác sẽ xoá 79–100 % lỗi, cả với descriptor mạnh (F56).
3. **D1.** Các chuỗi lỗi dài (≥ 30 % số lỗi trên 8/20 ô) là bằng chứng *nhất quán nhưng sai*. Mô hình hoá độ tin cậy
   không phá được chúng.
4. **P4.** Một phép chiếu làm ảnh đơn tốt hơn trên mọi dataset lại làm HMM tệ hơn trên một nửa số dataset. Tối ưu từng frame
   có thể làm tăng phụ thuộc theo thời gian.
5. **D2.** Ngay cả oracle chọn họ theo từng đoạn chỉ thêm < +0,01 trên 5/10 ô.
6. **D4.** Mức độ tụ cụm của lỗi (ICC) tương quan với gain (r = −0,57) nhưng không dự đoán được giữa dataset. Sai số lớn
   nhất ở dữ liệu căn hàng (Nordland bị đoán thấp) và ở KITTI / MSLS (bị đoán cao).
7. **Thang ablation W9.**

   | Thành phần | ΔR@1 |
   |---|---|
   | HMM cơ bản | +0,119 |
   | Chọn mô hình | +0,010 |
   | V1 | +0,002 |
   | Lag | +0,013 |

## 1.7 Danh mục thí nghiệm

| Mã | Nội dung | Báo cáo |
|---|---|---|
| E01–E37 | Nền tảng v1: emission, chuyển tiếp, vận tốc, 6DoF, offline | `research/handoff_v4/04_THI_NGHIEM.md`, `10_ALL_RESULTS.md` |
| E38–E52 | Selector v2/v3, stacking, chế độ, ρ̂ / T1, oracle 2×2, hình học, mật độ, E49, H35 | `research/final/00–10`, `W3_STATS_E52.md` |
| E53–E57 | PROTOCOL v4/v5: V1, U1, T1/T2/T3, conformal, runtime, U1+V1, lượng calibration | `E53_STATS.md`, `E54_STATS.md`, `E56_U1V1.md`, `E57_CALFRAC.md` |
| B12–B15 | HVPR / SeqNet, MPF, Doan HMM, backend CaseVPR | `W8_COMPARE.md` |
| W7 | Pilot X1, C3, U3, W1, X2, X3, X3b, T3, X4 | `W7_PILOTS*.md` |
| V8 D1–D4, P1–P10 | Chẩn đoán và pilot V8 (calibration) | `V8_PILOTS.md`, `V8_D4_LAW.md`, `research/pilots/out_v8/` |
| G2 / W16 | CaseVPR end-to-end (chính thức + 100 cấu hình hiệu chỉnh) và E53 trên CaseNet, 33 ô | `G2_CASEVPR_E2E.md` |
| G1 / W20, W20c | PROTOCOL v6 trên G1 | `V6_STATS.md`, `out_v8/g2/g1_boreas_v6/h49/H49.md` |
| G3 / W21 | PROTOCOL v7 trên G3 (28 ô) | `V7_STATS.md`, `out_v8/g2/g3_boreas_v7/h50/H50.md` |

## 1.8 Suy luận và đánh giá của Claude (có dẫn bằng chứng)

**I1 — Suy luận đã bão hoà; biên giới là bằng chứng.** Đây là kết luận chiến lược quan trọng nhất.
- Phía suy luận, các bước cải tiến đều nhỏ:
  - mọi cải tiến sau HMM cơ bản cộng lại ≈ +0,025 (W9);
  - oracle chuyển họ < +0,01 (D2);
  - mọi ý tưởng suy luận của V8 (MBR, switching, độ tin cậy ẩn) đều ≤ +0,01 hoặc âm.
- Phía bằng chứng, khoảng trống lý thuyết vẫn còn 79–100 % lỗi (D3, oracle 2×2).
- Những gì đã thực sự nâng R@1 đều là **thông tin mới**: descriptor tốt hơn, hình học cho descriptor yếu, descriptor thứ hai
  có cổng.

**I2 — Mô hình hoá phụ thuộc chỉ sửa độ tự tin, không sửa thứ hạng.**
- AR whitening và T1 làm NLL giảm rõ, nhưng R@1 gần như không đổi. P7 và P4 không đạt.
- Aliasing bền theo thời gian là bằng chứng nhất quán nhưng sai (D1). Không cách đánh lại trọng số nào trên cùng tín hiệu phá
  được nó.

**I3 — Tối ưu cho từng frame khác tối ưu cho cả chuỗi (P4).**
- Descriptor dùng trong bộ lọc nên được huấn luyện với mục tiêu phạt lỗi tương quan theo thời gian, tức là huấn luyện xuyên
  qua bộ lọc.
- Đây là ứng viên tốt nhất cho một "nguyên lý mới" (Phần 4, V9-3).

**I4 — Cùng descriptor, cấu trúc thắng học, và thắng nhiều hơn khi phân phối dịch chuyển.**
- Ưu thế của CaseVPR chỉ nằm ở descriptor (F57).
- Khoảng cách lớn nhất khi dịch chuyển mạnh: đêm +0,034, tuyến mới +0,019…+0,024. Nhỏ khi ít dịch chuyển: g3p +0,004,
  G1 +0,003.
- Giả thuyết (chưa kiểm): bộ tổng hợp thời gian học được khớp thống kê thời gian của miền huấn luyện, còn prior topo bản đồ
  cộng tempering hiệu chỉnh thì chuyển giao được.
- Cần một thí nghiệm có kiểm soát (V9-1); đây là xương sống cho bài A\*.

**I5 — "Có cổng theo calibration" là mẫu thành công lặp lại, nhưng có giới hạn.**
- Thành công: U1 (H40 → H46) và T3 (H47 → H48).
- Giới hạn: cổng ước lượng trên fold nhỏ không ổn định với descriptor mạnh (P10, SALAD). Nên đặt cổng ở mức thô hơn (gộp
  theo descriptor qua nhiều dataset, empirical Bayes), không ở từng ô.

**I6 — Lợi ích = khoảng trống của ảnh đơn × hệ số chế độ.**
- Chế độ (căn hàng map / query, ngoài bản đồ, loại đồ thị) quyết định nhiều hơn độ tụ cụm của lỗi (D4).
- Một "luật" có giá trị phải mô phỏng được cơ chế, không chỉ hồi quy trên một chỉ số (V9-6).

**I7 — Descriptor mạnh bão hoà trên dữ liệu dễ; giá trị nằm ở điều kiện khó.**
- G1 xác nhận được nhưng mang ít thông tin (lỗi ảnh đơn < 1 %).
- Benchmark cho bài A\* phải nhấn vào đêm, mùa và tuyến mới.

**I8 — Đăng ký trước đáng giá chi phí.**
- Bắt được ≥ 4 ảo tưởng trước đây.
- Chặn 8/8 pilot V8 trước khi tiêu dữ liệu xác nhận.
- Mọi claim tiêu đề sống sót 7/7 lần trên dữ liệu chưa thấy.
- Cái giá: các ý tưởng "đẹp" chết sớm. Đó là thông tin, không phải thất bại.

**I9 — Điểm yếu thống kê.**
- Ít traversal test: đơn vị bootstrap là khối 50 frame trong 2–8 traversal.
- G1 và G3 đều là Boreas: cùng xe, cùng camera, cùng thành phố.
- Ngoài Boreas, claim "thắng CaseVPR" chỉ dựa trên ô đã thấy (F57).

**I10 — Loại đóng góp hiện có.** Đánh giá nghiêm ngặt + hệ thống hiệu chỉnh + phân tích cơ chế. Chưa có nguyên lý mới.

## 1.9 Hạn chế và đe doạ tính hợp lệ

1. Calibration lấy trên cùng tuyến với test. Chuyển giao không nhãn thất bại (P6).
2. Chế độ đồng bộ (Nordland, QUT) gần như oracle; báo riêng.
3. Ít traversal test cho Oxford, Boreas, G1, G3; CI theo khối hiểu thiếu phương sai giữa các traversal.
4. Chỉ có một SOTA end-to-end (CaseVPR). JIST / SeqVLAD chạy ngoài miền; chưa chạy trên benchmark chuẩn theo giao thức
   của chính họ.
5. Quay lại / ngoài bản đồ (KITTI) chưa giải quyết.
6. 6DoF chưa kiểm trên server chính thức.

---

# Phần 2 — Kỹ thuật và vận hành (rút gọn)

Chi tiết: `research/ISSUES.md` A01–A78, `handoff/archive_2026-12-02/PDF2_*.md`, `handoff/Process/OPERATING_GUIDE.md`.

**Tài nguyên:**
- Kaggle: 20 tài khoản, mỗi tài khoản 5 phiên CPU (4 vCPU) và 2 phiên L4×4 (VM 48 vCPU).
- Container cục bộ: 4 vCPU, chỉ dùng cho code, test và kiểm thử ≤ 2 ô (D36). Đĩa còn ≈ 3 GB.
- Feature bank nằm trên các dataset Kaggle public của `acc21` (`research/sched/sources.py`).

**Quy trình một đợt (đã chạy W6–W21, không mất kết quả):**
1. Job list `research/sched/waves/jobs_wN.txt`, mỗi dòng `python -m <module> <sub> <ds> <desc>`.
2. `plan.py --eps 0 --l4`.
3. Một worktree mỗi đợt tại `$SP/wt_<w>`.
4. `orchestrate.py`; đặt `SP` và `accounts_used` trước lần chạy đầu.
5. Nhập: `import_worktree.py <wt> -<w>-`.
6. Script thống kê trong `research/audit/`.
7. Báo cáo vào `research/reports/`.

**Quy tắc của người dùng (bắt buộc):**
- D28: cùng kết quả thì chọn đường nhanh hơn.
- D29: dùng mọi tài khoản.
- D33: replica — bản đầu tiên về là bản thắng.
- D36: > 2 ô thì chạy trên Kaggle.
- D37: không chọn đường chậm để tránh hỏi; dataset tạo public ngay.
- D38: L4 cho ô nặng; replica cho ô chậm; tự nối các stage; kiểm một kernel chạy được trong 5 phút.

**Bài học (nhóm; mã A trong ISSUES):**

| Nhóm | Quy tắc rút ra | Mã |
|---|---|---|
| Registry / provenance | Kernel chỉ ghi dòng mới, gộp ở máy chủ. Chạy thử cục bộ phải chuyển hướng `REG` / `ROOT`. Stage theo đường dẫn tường minh (WIP từng lọt vào commit khoá) | A71, A77 |
| Lập lịch Kaggle | Push chỉ thành công khi có dòng "successfully". Một cổng API dùng chung. Trạng thái đọc bằng regex, không suy từ từ khoá. Không dùng CPU cục bộ cho pilot. Đóng gói `research/pilots` | A70, A73, A74, A76 |
| Dữ liệu | Dataset private ghim job vào một tài khoản → làm public. Chờ `ready` và liệt kê layout trước khi mount. Mount theo tên thư mục | A75, A78 |
| Chính xác số | So float bằng dung sai tương đối. Kết quả phải bất biến bit theo cách chia khúc. Thuật toán mới phải có bản tham chiếu dense trong test | A66, A68, A72 |
| Giao thức | Agent phụ cũng tuân PROTOCOL (chỉ đưa dữ liệu calibration). Không đọc kết quả dở dang. Quy tắc quyết định viết trước pilot | A63, A69 |
| Bảo mật | Token Kaggle chỉ ở `$SP/secrets/accounts.tsv` (chmod 600), đọc qua `$SP/kag.sh`. Không bao giờ vào repo, log, memory hay chat. Quét `KGAT_` trước commit. **20 token đã dán trong chat: nên đổi** | B1 |

---

# Phần 3 — Trạng thái và resume

**Trạng thái 04/12 ~01:40 UTC (người dùng ra lệnh dừng):**
- Mọi agent, orchestrator, dispatcher cục bộ đã tắt; không còn tác vụ hẹn giờ. Commit cuối: xem `git log`.
- **Việc dở (làm theo thứ tự khi tiếp tục):**
  1. C7 trên G4: ô `nclt:g4 megaloc 0` (kernel `acc07/hmm-l4cpu-w22-003`) chưa nhập. Tải output
     (`$SP/kag.sh acc07 kernels output ... --file-pattern`), `research/sched/waves/import_worktree.py`, rồi
     `python3 research/audit/stats_v8.py research/registry/runs.jsonl research/reports/V8_STATS.md`. Nếu kernel lỗi:
     chạy lại y hệt (PROTOCOL v8: lỗi chạy lại y hệt). Ghi F68 + D44, điền `__C7_*__` trong `ke_hoach/BAO_CAO_V9.md`.
  2. V9-7: sVPR còn 8/20 ô, UniPR-3D 7 job GPU (`$SP/v9s/chain_unipr.sh`, state `$SP/v9s/gd_w9f_s2un_*.json`),
     cập nhật báo cáo bằng `research/audit/v9_sota_compare.py`.
  3. V9-4: 4 ô boreas:all bước 2 (`bash $SP/v9d/imp_s2.sh`; không đổi kết luận NO-GO). V9-2: ô boreas:g1 caseseq (mô tả).
  4. V9-9: kernel đo thời gian GPU chưa xây.
- Scratchpad `$SP` mất khi container mới: khi đó dùng output trên Kaggle (tên kernel trong `$SP/orch/state_*.json`
  đã mất → tìm bằng `kernels list --user <acc>`).
- Đợt V9 và xác nhận G4 xong; kết quả cuối ở `ke_hoach/BAO_CAO_V9.md`, `research/reports/V9_*.md`, `V8_STATS.md`.
- Không agent hay tác vụ hẹn giờ nào còn chạy sau phiên này (xem §6 của báo cáo V9 cho phần còn dở).

**Vị trí code và dữ liệu:**

| Loại | Vị trí |
|---|---|
| Code lõi | `hmmloc/`: `hmm.py`, `smooth.py`, `edge.py` (V1), `fuse.py` (U1), `conformal.py` (T2), `select.py`, `_cfast.py` (kernel C; `HMMLOC_SLOW=1` chạy code cũ) |
| Thí nghiệm | `hmmloc/exp/e53_v4.py` (phương pháp cuối), `e54_t3.py`, `bench.py` (G1: `g1`; G3: `g3p`, `g3n`, `g3a`, `g3b`), `b12…b15` |
| Pilot V8 | `research/pilots/v8_diag.py` (fold / arm dùng lại được), `v8_metric.py`, `v8_p7.py`, `v8_p9.py`, `v10_gated_geo.py` |
| Pilot V9 | `research/pilots/v9_learn.py` (V9-1), `v9_caseseq.py` (V9-2), `v9_fil.py` + `hmmloc/filt_learn.py` (V9-3, forward khả vi), `v9_multimap.py` (V9-4), `v9_mech.py` (V9-6), `v9_sota_*.py` + `kaggle/v9_sota/` (V9-7) |
| GPU | `research/sched/gpu_dispatch.py` (RTX → L4 → T4, ngắt sau 10 phút không output, 3 lần / tầng, `gpu_guard`), `kaggle/gpu_guard.py`, sổ `research/sched/gpu_ledger.jsonl` |
| Thống kê | `research/audit/`: `stats_e53.py`, `stats_v6.py` / `stats_v7.py` (C5 / C6), `stats_v6_h49.py` / `stats_v7_h50.py`, `g2_casevpr_compare.py`, `v8_d4_law.py`, `paper_figures.py` |
| Kernel Kaggle | `kaggle/cpu/build_cpu.py` (runner CPU / L4), `kaggle/g2_casevpr/` (CaseVPR end-to-end), `kaggle/g1_boreas/`, `kaggle/g3_boreas/` (trích Boreas), `kaggle/p10_geom/` |
| Dữ liệu mới | `research/data/G1_NEW_DATA.md`, `G3_NEW_DATA.md`, `G4_NEW_DATA.md`. Dataset public `boreas-vpr-dump-v6`, `-v7a/b/c`, `g3-casenet-boreas-*`, `nclt-vpr-dump-g4a…e`, `-g4map`, `g4-casenet-nclt-a/b`, `nclt-cam5-g4a…c` (ODbL) |
| Bài báo | `research/final/08_PAPER_OUTLINE.md`, `11_NOVELTY_V1_T2.md`, hình ở `research/final/figures/` |

**Blocker:**

| # | Blocker | Ai |
|---|---|---|
| B1 | Token không theo sang container mới: tạo lại `$SP/secrets/accounts.tsv`. Nên đổi token | Người dùng |
| B2 | `blockstats.npz` / `frames.npz` bị gitignore; muốn chạy lại thống kê thì tải output kernel (`research/sched/observed.jsonl`) | Agent |
| B3 | Dữ liệu xác nhận sạch còn lại ít (Boreas Aug-06, Oxford Radar 2019, KITTI-360); G5 cần chọn trước khi chạy V10 | Người dùng + agent |
| B4 | Duyệt hướng V10 ở §4.4 | Người dùng |
| B5 | Đổi token Kaggle đã dán vào chat; dán nhãn lại giấy phép ODbL cho dataset NCLT cũ (A85e) | Người dùng |

**Resume:**

```bash
python3 tests/test_hmm_core.py
```

```bash
python3 tests/test_speed_exact.py
```

```bash
export SP=<scratchpad>
```

Sau đó: `plan.py <jobs> <plan.json> --eps 0 --l4`, rồi `orchestrate.py <plan.json> $SP/orch --wave <w> --kag $SP/kag.sh`.

**Ba việc tiếp theo:**
1. Viết bài 1 (RA-L / ICRA / IROS), rồi bản T-RO, với tiêu đề F57–F60, F66, F68.
2. V10-1 (nếu người dùng duyệt): gộp đa bản đồ ở mức emission có hiệu chỉnh tương quan (§4.4).
3. Hoàn tất V9-9 (kernel đo thời gian GPU) và UniPR-3D (V9-7).

---

# Phần 4 — Đánh giá A\* và hướng mới (ý kiến của Claude, cần người dùng duyệt)

## 4.1 Đủ A\* chưa?

| Venue | Đánh giá | Lý do |
|---|---|---|
| RA-L / ICRA / IROS | **Đủ** | F57–F60, F66, F68: 8 tập xác nhận gồm 1 ngoài Boreas; cùng descriptor thắng CaseVPR, JIST, SeqVLAD |
| T-RO | **Đủ sau khi viết** (04/12) | Hai thiếu sót đã lấp: thêm SOTA end-to-end (V9-7) và dataset ngoài Boreas (G4) |
| CVPR / ICCV / ECCV / RSS | **Chưa** | Vẫn thiếu nguyên lý mới: V9-2…V9-5 không thành phần nào qua cổng. Luận điểm "vì dịch chuyển" (I4) bị V9-1 bác. Lợi tuyệt đối trên descriptor mạnh nhỏ |

**Reviewer A\* sẽ hỏi gì, và ta đang ở đâu:**

| # | Câu hỏi của reviewer | Trạng thái |
|---|---|---|
| 1 | "HMM cho VPR đã có từ 2014–2019. Cái gì mới?" | Chưa có câu trả lời ở mức nguyên lý |
| 2 | "Chỉ so với CaseVPR, và không theo giao thức chuẩn của họ" | **Đã có** (V9-7): JIST, SeqVLAD đủ; sVPR một phần; cả cài đặt của tác giả và cấu hình hiệu chỉnh |
| 3 | "+0,003 trên G1 là nhỏ" | Trả lời bằng mức giảm lỗi tương đối (−73 %) và kết quả ban đêm (+0,034), nhưng vẫn yếu |
| 4 | "Mọi dữ liệu mới đều là Boreas" | **Đã có**: G4 (NCLT, F68) |
| 5 | "KITTI / quay lại thì sao?" | Hạn chế đã biết |
| 6 | "Calibration trên cùng tuyến" | Đã có: 25 % nhãn là đủ. Chưa có: 0 nhãn |

## 4.2 Luận điểm cho bài A\*: "Bằng chứng, không phải suy luận"

**Câu chuyện.** Với descriptor cố định, một HMM hiệu chỉnh đúng đã gần tối ưu về suy luận (I1). Nó thắng mô hình chuỗi
học end-to-end, nhất là khi phân phối dịch chuyển (I4). Giới hạn còn lại nằm ở *phụ thuộc của bằng chứng*: lý thuyết còn
79–100 % lỗi có thể xoá. Vì vậy bước tiến tiếp theo phải là **tạo ra bằng chứng giải tương quan**, không phải thêm một bộ
lọc thông minh hơn.

**Ba khối bằng chứng cần có:**
1. Thí nghiệm có kiểm soát "cấu trúc vs học" với cùng lượng dữ liệu (V9-1, V9-2, V9-7).
2. Một thành phần mới tạo bằng chứng giải tương quan và vượt H35v4 (V9-3, V9-4, V9-5).
3. Xác nhận ngoài Boreas (V9-8).

Kế hoạch hai bài:
- **Bài 1** (viết ngay, RA-L / ICRA / IROS): kết quả hiện có.
- **Bài 2** (A\* / T-RO): luận điểm trên.

## 4.3 Danh mục thí nghiệm V9 (đã chạy 03–04/12; kết quả theo luật khoá ở bảng dưới)

| Mã | Kết quả (F-ID) |
|---|---|
| V9-1 | NO-GO, không STOP: 18/19 dataset HMM ≥ học, +0,116; ρ −0,20 (F60) |
| V9-2 | NO-GO: 4/17; T1 đúng 38/38 (F61) |
| V9-3 | STOP: −0,027, 0/10 dataset dương (F62) |
| V9-4 | Bước 1 MỞ (0,452); bước 2 map-U1 NO-GO (F63) |
| V9-5 | Không đủ điều kiện, c1 trượt (F64) |
| V9-6 | STOP, R² 0,081 (F65) |
| V9-7 | JIST +0,143, SeqVLAD +0,136; sVPR E53 đủ 20/20 ô (v9; chưa chạy lại bảng so sánh); UniPR-3D 15/18 ô E53 (F66) |
| V9-8 | G4 sẵn sàng (F67); PROTOCOL v8: **C7 ĐẠT 4/4 ô chính** (F68b, D44), H53 đạt (F68) |
| V9-9 | Đo thời gian GPU xong (v9, §0.2); bảng Pareto chưa sinh lại |

Thiết kế gốc (giữ để đối chiếu):

| Mã | Thí nghiệm | Giả thuyết / vì sao | Tài nguyên | Cổng đi tiếp | Dừng khi |
|---|---|---|---|---|---|
| **V9-1** | **Cấu trúc vs học, cùng dữ liệu.** Huấn luyện bộ tổng hợp thời gian (temporal conv kiểu SeqNet, transformer nhỏ) trên chuỗi calibration của từng ô, từ descriptor đã cache. So với H35v4 trên cùng calibration | I4. H51: HMM ≥ mô hình học trên ≥ 2/3 dataset, và khoảng cách tăng theo mức dịch chuyển (Spearman > 0) | CPU Kaggle, ~100 ô, ~1–2 h wall | Đạt trên ô đã thấy → khoá cho G4 | Mô hình học ≥ HMM trên > 1/2 dataset → chuyển câu chuyện sang "bổ trợ" (V9-2) |
| **V9-2** | **HMM chồng lên descriptor chuỗi của CaseVPR** | H52: H35v4 trên descriptor chuỗi > CaseVPR end-to-end trên ≥ 2/3 dataset. Kiểm cả T1: ρ̂ cao hơn → β∞ nhỏ hơn | GPU L4 (dump; kernel `kaggle/g2_casevpr` đã có) + CPU | ≥ 2/3 dataset dương | ≤ 1/3 |
| **V9-3** | **Học emission xuyên qua bộ lọc** (filter-in-the-loop). Phép chiếu tuyến tính W + τ học bằng cách cực đại log-likelihood forward của đường GT; huấn luyện leave-one-dataset-out theo descriptor | I3. Mục tiêu tự phạt lỗi tương quan theo thời gian. Ứng viên nguyên lý mới; cần rà prior art về differentiable filters [L] | CPU (torch có sẵn trên Kaggle), ~1 ngày code | Pilot calibration: > H35v4 trên ≥ 2/3 dataset, không dataset < −0,005 | Không dataset nào > +0,005 |
| **V9-4** | **Emission nhiều trải nghiệm** (nhiều traversal bản đồ). Bước 1 là chẩn đoán: đo đồng xuất hiện lỗi giữa bản đồ A và B so với tương quan trong một bản đồ | D3: bằng chứng ít tương quan hơn → lợi lớn. Ý tưởng experience maps đã có [L]; phần mới là cổng theo phụ thuộc | CPU, rẻ (descriptor đã có: Boreas, Oxford, 4Seasons, NCLT) | Tương quan lỗi giữa bản đồ ≤ 0,5 × trong bản đồ → xây U1 theo bản đồ | > 0,8 × |
| **V9-5** | **Cổng phân tầng cho hình học** (sửa P10). Co cổng của fold về mức descriptor, gộp qua dataset; phân tích lại output P10 đã lưu | I5. Biến "hình học cho descriptor yếu" thành quy tắc khoá trước | Rất rẻ (đã lưu) | Cả 3 tiêu chí P10 đạt ở dạng thăm dò → đăng ký trước trên G4 | Tiêu chí 1 vẫn trượt |
| **V9-6** | **Bộ dự đoán gain theo cơ chế.** Mô phỏng HMM trên quá trình bằng chứng tổng hợp khớp thống kê calibration (độ chính xác, phân bố độ dài chuỗi lỗi, ρ̂, tỉ lệ ngoài bản đồ, căn hàng) | Cứu luận đề III: D4 hồi quy chỉ đạt R² 0,25. Tiêu chí khoá: LODO R² ≥ 0,5 | CPU rẻ; cần `frames.npz` (chạy lại trên Kaggle) | R² ≥ 0,5 | R² < 0,3 |
| **V9-7** | **Thêm SOTA end-to-end theo giao thức chuẩn**: JIST, SeqVLAD (trọng số chính thức), và một phương pháp chuỗi 2025–26 có code (rà tài liệu trước). Chạy trên Nordland, Oxford, MSLS-seq theo metric của họ và của ta | Reviewer #2: bắt buộc cho A\* | GPU L4, 1–2 ngày | — (bắt buộc) | — |
| **V9-8** | **G4: dữ liệu chưa từng thấy ngoài Boreas** + PROTOCOL v8 (C7 lặp lại, H51, cùng các thành phần thắng ở V9-2…V9-5) | I9, reviewer #4. Ứng viên: các phiên NCLT chưa dùng (robot Segway, đổi mùa), Oxford Radar RobotCar 2019 (cần kiểm trùng với traversal Oxford đã dùng), KITTI-360 (quay lại). Rẻ nhất: Boreas "Aug-06" + "Jul/Aug" (nhưng cùng nền tảng) | GPU trích 2–4 h wall; cần kiểm licence | Khoá trước khi chạy bất kỳ phép tính nào | — |
| **V9-9** | **Pareto tính toán – độ chính xác**: ms/frame và FLOPs của descriptor ± HMM ± hình học có cổng, so với CaseVPR | Khung robotics: descriptor rẻ + HMM ≈ descriptor nền tảng ảnh đơn | Kết quả đã lưu + đo thời gian ≤ 2 ô cục bộ | — | — |

## 4.4 Đề xuất V10 (ý kiến của Claude, cần duyệt)

| Mã | Thí nghiệm | Vì sao | Cổng |
|---|---|---|---|
| V10-1 | Gộp đa bản đồ ở mức emission: likelihood kết hợp có hiệu chỉnh tương quan dựa trên φ_AB (V9-4 bước 1), thay cho gộp posterior của map-U1 | Bằng chứng ít phụ thuộc đã đo được (0,45×) nhưng map-U1 không chuyển thành độ chính xác | Pilot calibration, khoá trước; cùng luật V9-4 bước 2 |
| V10-2 | Emission học có regularisation / dừng sớm trên dataset để riêng | V9-3 thất bại vì học quá khớp nguồn | Giả thuyết mới, khoá trước |
| V10-3 | Bài 1 + T-RO | Đủ bằng chứng (F57–F60, F66, F68) | — |
| V10-4 | G5: tập xác nhận kế tiếp (Oxford Radar 2019 hoặc KITTI-360) cho mọi thành phần mới | Mỗi thành phần cần tập chưa từng thấy | Chọn từ pose trước khi chạy |

## 4.5 Không làm nữa (bằng chứng đã đủ)

- MBR và các biến thể quyết định Bayes; chọn họ / BMA online; độ tin cậy ẩn.
- Các biến thể AR mới.
- Chuyển giao không nhãn kiểu ngây thơ; tự chỉnh τ/β; neo lại.
- Tiêu chí VoI; trạng thái dưới nút; U1 không cổng; thêm họ vào stacking.
- Xác nhận thêm trên Boreas cùng điều kiện (lợi ích biên giảm dần).
- Cổng theo từng ô cho descriptor mạnh.

## 4.6 Câu hỏi mở (tự phản biện)

1. (Đã trả lời bởi V9-1.) Mô hình học KHÔNG thắng khi cùng dữ liệu (18/19), nhưng lợi thế không tăng theo dịch chuyển:
   câu chuyện là "hiệu quả dữ liệu", không phải "vì dịch chuyển".
2. (V9-3 đã STOP.) Nếu làm lại emission học (V10-2), vẫn phải rà differentiable filters / end-to-end HMM trước khi claim.
3. Có bảo đảm lý thuyết nào gắn D3 với lợi ích của V9-4, theo kiểu "lợi ích ≈ f(tương quan lỗi giữa các kênh)"? Nếu có, đó
   là phần lý thuyết cho bài A\*.
4. Bài toán quay lại / ngoài bản đồ (KITTI-360): làm thành đóng góp hay ghi là hạn chế?
