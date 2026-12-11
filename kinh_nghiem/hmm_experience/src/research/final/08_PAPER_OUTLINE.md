# 08 — Dàn ý paper (đề xuất)

**Tiêu đề làm việc:** *When does temporal filtering help visual place recognition? A calibrated HMM study across 21
datasets, with sparse geometric evidence propagation.*

**Thông điệp chính:**
- Một HMM hiệu chỉnh trên node bản đồ là baseline mạnh và an toàn.
- Lợi ích của nó do **chế độ dữ liệu** quyết định chứ không do độ khó.
- Nút thắt còn lại nằm ở **cấu trúc phụ thuộc của emission**.
- Bằng chứng hình học thưa, chọn theo value of information, lan truyền hiệu quả qua bộ lọc.

## Cấu trúc

1. **Giới thiệu.**
    - VPR theo chuỗi: SeqSLAM, HMM, descriptor chuỗi học được.
    - Câu hỏi "khi nào lọc theo thời gian có ích".
    - Đóng góp: (i)–(iv) bên dưới.
    - Không claim mới cho lọc Bayes / HMM (Hansen 2014, Badino 2011, HM⁴).
2. **Phương pháp.**
    - HMM trên node: kernel theo mét, leak / null.
    - Emission softmax-τ với tempering β.
    - Họ chuyển động: fixed, IMM+ME.
    - Hiệu chỉnh trên calibration.
    - Lý thuyết T1: β∞ = (1−ρ)/(1+ρ) cho bằng chứng phụ thuộc AR(1).
3. **Giao thức đánh giá.**
    - 21 dataset, 10 descriptor, phân chia calibration / test theo sequence.
    - Không tune trên test.
    - Bootstrap cụm, few-cluster, NI, meta-analysis.
    - Tập xác nhận khoá trước (E49).
4. **Kết quả 1: benchmark.**
    - HMM so với ảnh đơn so với SeqSLAM (20/21, 16/21).
    - Bản đồ chế độ: tỉ lệ lỗi sửa được, H2 bác bỏ.
    - Tập xác nhận.
5. **Kết quả 2: thành phần mô hình.**
    - IMM chỉ có lợi ở G1; LV một mình hại; IA không độc lập; T1 dự đoán β*.
    - Oracle 2×2: emission là nút thắt (83–99 %).
6. **Kết quả 3: chọn mô hình.**
    - Cross-fit + chặn (S3) không hơn v1: kết quả âm, đăng ký trước.
    - Stacking cải thiện NLL.
    - Chặn M0 tránh thua trên traversal chưa thấy.
    - Thảo luận: few-sequence calibration.
7. **Kết quả 4: lan truyền hình học.**
    - Giao thức công bằng S5 / H5.
    - Suy giảm theo khoảng cách và độ thưa.
    - VoI: 1/3 ngân sách đạt 93–100 % lợi ích.
    - Đếm đôi bằng chứng và bằng chứng sai (giới hạn).
8. **Giới hạn.**
    - KITTI (quay lại / ngoài bản đồ), descriptor gần trần, MSLS.
    - Few-cluster.
    - Hình học chỉ NetVLAD, 5 dataset.
9. **Kết luận.**

## Hình / bảng chính (đều sinh từ registry)

| # | Nội dung | Nguồn |
|---|---|---|
| Hình 1 | Forest plot ΔR@1 HMM − ảnh đơn và − SeqSLAM theo dataset, nhóm theo chế độ | `PHASE_A_STATISTICAL_AUDIT.md` §dataset |
| Hình 2 | Tỉ lệ lỗi sửa được theo chế độ (H28) | `H2_H28_GAIN_CURVE.md` |
| Hình 3 | ρ̂ → β* dự đoán so với chọn (T1) | F31 (E42) |
| Hình 4 | Lan truyền hình học: R@1 theo khoảng cách và độ thưa; đường cong VoI | `04_GEOMETRIC_PROPAGATION.md` |
| Bảng 1 | Theo chế độ: ảnh đơn / SeqSLAM / v1 / S3 / S4 | `E38_SELECTOR_TABLE.md` |
| Bảng 2 | So sánh họ mô hình | `FAMILY_CONTRASTS.md` |
| Bảng 3 | Oracle 2×2 | F32 (E43) |

## Việc phải xong trước khi nộp

- Rà soát tài liệu có hệ thống cho VoI-trong-HMM (claim mới chính).
- k09 cho MSLS, hoặc ghi rõ giới hạn (Oxford đã xong, W4).
- ~~Khoá và chạy H35 trên dữ liệu chưa dùng~~: **xong** (W3, F40). H35 là phương pháp chính của paper.
- Bảng chính dùng E52 (một phiên bản code cho mọi ô) thay cho E38.

---

## Cập nhật v2 (02/12/2026, sau W6–W10) — dàn ý đề xuất thay thế

**Tiêu đề làm việc:** *Calibrated HMM stacks with edge evidence and adaptive commitment for sequential VPR: two
pre-registered confirmations and four re-implemented sequence baselines.*

**Thông điệp chính (mọi số có run_id, `ke_hoach/BAO_CAO_KET_QUA_W6_W10.md`):**
- Phương pháp cuối H35v4 = stacking 10 họ HMM (chọn trên calibration, chặn M0) + **V1 bằng chứng cạnh** (thay đổi ngoại hình
  là quan sát của chuyển tiếp; H39 đạt) + **T2 cam kết thích nghi** (H42 đạt 21/21). Hơn ảnh đơn +0,143 R@1 (dev), +0,189 trên
  tập xác nhận v4 chưa từng thấy (C4/C4b, F49).
- Hơn bốn baseline chuỗi tái hiện trên **cùng ô, cùng khối test**: Doan'19 HMM +0,116, backend CaseVPR +0,086, MPF +0,034 (ours
  một descriptor vs 3–6), SeqNet/HVPR (W8b); thứ hạng tái lập trên v4 (F46).
- Thời gian thực trên 1 lõi CPU (E55).
- Kết quả âm đăng ký trước được báo cáo như đã thực hiện: U1 (H40), T1 (H41), conformal S1/S3 (H43, H45), T3 (H47).

**Cấu trúc:** 1 Giới thiệu · 2 Mô hình (HMM trên node, emission τ/β, 10 họ, V1 Mealy-HMM, stacking + chặn M0, làm mịn
fixed-lag chính xác, T2) · 3 Giao thức (PROTOCOL v3–v5, calibration/test theo chuỗi, 3 tập xác nhận khoá trước v2/v3/v4,
bootstrap cụm + DerSimonian–Laird) · 4 Kết quả chính (dev 126 ô, xác nhận v4) · 5 So sánh baseline (W8) · 6 Ablation W9 + thời
gian chạy E55 · 7 Phân tích: khi nào HMM giúp (chế độ dữ liệu, F51: descriptor yếu + HMM ≈ descriptor mạnh trên dữ liệu theo
tuyến), KITTI (F26) · 8 Kết quả âm (U1, T1, S, T3, pilot X) · 9 Giới hạn · 10 Kết luận.

**Bảng / hình mới:** Bảng A `E53_STATS.md` (H39–H47, C3/C4); Bảng B `W8_COMPARE.md` (4 baseline, dev + v4); Bảng C `w9_ablation.py`
(thang V0→V7); Hình D E55 (ms/frame theo M); Hình E F51 (NetVLAD+HMM vs ảnh đơn SALAD/MegaLoc).
Hình đã sinh (02/12, `research/audit/paper_figures.py` → `research/final/figures/`): `fig_w8_forest` (ΔR@1 so với 4 baseline,
dev và v4), `fig_delay_curves` (độ chính xác theo độ trễ: fixed-lag chính xác vs T2), `fig_runtime` (E55).

**Còn phải xong:** đóng W6b (C3, H44, H46) và W8b/W8g (B12); chạy lại `w9_ablation.py` sau W6b để có khối xác nhận v3.
**Định vị đóng góp (rà soát tài liệu 01/12, `11_NOVELTY_V1_T2.md`):** V1 và T2 đều là cải tiến tăng dần, KHÔNG phải ý tưởng mới về
nguyên lý — không claim "lần đầu coi thay đổi ngoại hình là quan sát của chuyển tiếp" (đã có: Newson & Krumm 2009 map matching,
Xu et al. RA-L 2021 topometric, TRAIL ECCV 2026 học được). Claim được: dạng đóng, không cần học, một tham số trên descriptor toàn
cục trong HMM bản đồ có thứ tự với làm mịn chính xác, γ = 0 trùng HMM cố định, lợi ích tập trung ở tốc độ thay đổi; T2 "theo hiểu
biết của chúng tôi lần đầu trong VPR chuỗi" (nguyên lý đã có ở nhận dạng tiếng nói / phân loại chuỗi sớm). Đóng góp chính của paper
là phương pháp + giao thức đánh giá đăng ký trước (hai lần xác nhận độc lập, bốn baseline trên cùng ô).
