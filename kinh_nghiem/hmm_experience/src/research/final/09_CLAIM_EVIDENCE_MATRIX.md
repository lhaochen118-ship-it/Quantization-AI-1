# 09 — Ma trận claim → bằng chứng → khoảng trống (10 câu hỏi của Master Execution Plan v1.0 §VII)

Mức bằng chứng:

| Mức | Ý nghĩa |
|---|---|
| [V] | lặp lại trên tập xác nhận chưa từng nhìn |
| [S] | ô phát triển, CI theo cụm |
| [R] | số cũ chưa tái lập |
| [H] | giả thuyết |

Mọi run nằm trong `research/registry/runs.jsonl`.

| # | Câu hỏi | Trả lời ngắn | Bằng chứng (run / báo cáo) | Mức | Khoảng trống |
|---|---|---|---|---|---|
| 1 | HMM tốt hơn ảnh đơn trong điều kiện nào? | Hầu như mọi nơi có chuỗi frame liên tục: 20/21 dataset, gộp +0.138. Lợi ích do **chế độ** quyết định: G0 đồng bộ sửa 90 % lỗi, G1 vận tốc thay đổi 46 %, G3 30 %, MSLS 8 % | E38 20261130-537…767; `PHASE_A_STATISTICAL_AUDIT.md` §dataset; F30 | [S], lặp lại trên E49 (13/14 NI, +0.15 trung bình) [V] | dataset few-cluster (7) |
| 2 | Khi nào HMM không có lợi? | (a) Quay lại / ngoài bản đồ (KITTI). (b) Descriptor gần trần trên traversal có vận tốc khác calibration (Oxford:alt SALAD / MegaLoc: v1 thua 0.02–0.05). (c) Đồ thị không gian rời rạc với emission yếu (MSLS DINOv2). **Không dự báo trước được** từ đặc trưng calibration (H27 bác bỏ) | `07_FAILURE_ANALYSIS.md` §1; `H27_REGIME_PREDICTION.md` | [S] / [V] cho (b) | bộ dự báo chế độ tốt hơn (H27 thất bại) |
| 3 | Vận tốc ẩn có thật sự cần? | **Chỉ ở chế độ vận tốc thay đổi** và **chỉ ở dạng IMM**: IMM − fixed +0.038 [+0.016, +0.060] ở G1, nhưng −0.012 (G0), −0.021 (G2). LV một mình hại (−0.031) | `FAMILY_CONTRASTS.md` | [S] | H24a (tách quan sát tức thời và tính bền) chưa đo trực tiếp |
| 4 | IMM có giải quyết hạn chế của LV? | **Có**: IMM − LV +0.036 [+0.026, +0.045], tốt hơn trên 16/21 dataset, tệ hơn trên 1. Mode rộng thêm vào (IMMB) không giúp (H25 bác bỏ) | `FAMILY_CONTRASTS.md` | [S] | độ trễ sau khi dừng (H24b) chưa đo |
| 5 | IA có lợi độc lập không? | **Không** về R@1: IA − LV+ME +0.001 [−0.003, +0.004]. Phần lý thuyết giữ được: T1 β∞ = (1−ρ̂)/(1+ρ̂) dự đoán β* trên 7/9 dataset; ρ̂ tăng theo tốc độ frame (H5) | `FAMILY_CONTRASTS.md`; F31 (E42) | [S] | β_t thích nghi theo ρ̂ cục bộ chưa thử |
| 6 | Selector v2 có tổng quát hoá tốt hơn? | Bộ chọn chính **S3: không** (S3 − S1 +0.001 [−0.001, +0.003]; trượt 5/5 tiêu chí B6). **Stacking S4: có**, mức nhỏ: R@1 +0.004 [+0.002, +0.007], NLL −0.038; lặp lại trên E49 (0.911 so với 0.899; NLL 0.366 so với 0.456). Chặn M0 của S3 tránh được thua lỗ của v1 trên Oxford:alt | `02_METHOD_SELECTOR_V2.md`; E49; **W3 / E52 run 20261130-780…932: H35 (S4v3 + chặn M0) đạt — tập xác nhận v2 không thua ô nào (13/13), dev NLL −0.075 so với v1** | S4: [S] + [V]; S3 âm: [S]; H35: [V] | — |
| 7 | Bằng chứng hình học có lan truyền hiệu quả qua HMM? | **Có**: HMM+geo hơn single+geo cùng ngân sách trên 11/12 ô (6 dataset × NetVLAD / SALAD, gồm Oxford, độ phủ 84–100 %). Lan truyền đến frame không có hình học (0.886 so với 0.820, CMU). VoI 1/3 ngân sách giữ trung vị 88 % lợi ích; tiêu chí ≥ 90 % trên ≥ 2/3 ô **không đạt** (5/12). Chống bằng chứng sai: yếu (H31 không đạt) | `04_GEOMETRIC_PROPAGATION.md` §8; E44 v2 run 768–779; E44–E46 run 520–524 | [S] | MSLS; hình học 6DoF |
| 8 | Đóng góp nào thực sự mới? | Ứng viên: (i) VoI chọn frame kiểm hình học trong HMM; (ii) định lượng lan truyền dưới giao thức công bằng; (iii) T1 liên hệ ρ̂ với β*; (iv) chẩn đoán oracle "nút thắt ở emission"; (v) bản đồ chế độ + benchmark 21 dataset với thống kê cụm. **Không mới**: HMM / lọc Bayes theo tuyến, HMM chọn ứng viên 6DoF | `06_RELATED_WORK_AND_NOVELTY.md` | [L] + [S] | rà soát tài liệu có hệ thống chưa đủ để claim (i) |
| 9 | Hạn chế chưa giải quyết | Quay lại / ngoài bản đồ; descriptor gần trần; aliasing của emission (83–99 % lỗi còn lại); bộ chọn cứng không ổn định; few-cluster; độ phủ hình học | `07_FAILURE_ANALYSIS.md`; F32 | [S] | — |
| 10 | Hướng giá trị nhất tiếp theo | (1)–(3) cũ đã làm ở W3 / W4: emission AR đạt về NLL (H36), hubness không (H37), H35 đạt, VoI không đạt tiêu chí. Tiếp theo: AR có reset khi quay lại; đường cong ngân sách VoI | `10_NEXT_RESEARCH_ROADMAP.md` | [H] | — |

## Bảng claim cho paper

| Claim | Được phép viết? | Lý do |
|---|---|---|
| HMM hiệu chỉnh hơn ảnh đơn trên 20/21 dataset, lặp lại trên tập xác nhận | **có** | [S] + [V] |
| HMM hơn SeqSLAM nhân quả, không thua dataset nào | **có** (16/21 có ý nghĩa) | [S] |
| Bộ chọn cross-fit + chặn (S3) cải thiện v1 | **không** | đối chiếu chính không có ý nghĩa |
| Stacking cải thiện hiệu chỉnh xác suất | **có**, kèm ngoại lệ G0 | [S], lặp lại trên E49 |
| Vận tốc ẩn (IMM) có ích khi vận tốc thay đổi | **có**, có điều kiện chế độ | [S] |
| IA cải thiện R@1 | **không** | CI chứa 0 |
| Lan truyền hình học công bằng | **có**: 11/12 ô, NetVLAD + SALAD, gồm Oxford (W4) | [S] |
| VoI đạt ≥ 90 % lợi ích dày với 1/3 lời gọi matcher | **không** (5/12). Được viết: "trung vị 88 %, tốt hơn chọn đều / ngẫu nhiên trên 11/12" | [S] |
| H35 (stacking + chặn M0) không thua ảnh đơn trên dữ liệu chưa thấy và cải thiện NLL so với v1 | **có** | [V] tập xác nhận v2 + [S] dev |
| Emission AR(1) có điều kiện cải thiện hiệu chỉnh xác suất | **có**, trừ chế độ quay lại | [S] |
| Hiệu chỉnh hubness cải thiện emission | **không** | H37 bác bỏ |
| Dự đoán trước khi nào HMM có ích | **không** | H27 bác bỏ |
