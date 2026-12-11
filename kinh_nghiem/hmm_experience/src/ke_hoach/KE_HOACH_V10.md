# V10 — Đánh giá A\* và danh mục hướng phát triển (04/12/2026, 14:30 UTC)

Nguồn số liệu: `research/FINDINGS.md` F01–F68b, `handoff/HANDOFF_V9.md`. Luật khoá: `research/PROTOCOL.md` addendum C.

## 1. Đã đủ A\* chưa? — Chưa. Đủ RA-L / ICRA / IROS; T-RO sau khi viết.

**Điểm mạnh thật (reviewer khó cũng phải nhận):**
1. Kỷ luật bằng chứng hiếm có: 8 tập xác nhận khoá trước, mọi claim tiêu đề sống 8/8 (F35…F68b).
2. Cùng descriptor, thắng 4 SOTA chuỗi end-to-end: CaseVPR (+0,020 / G1 +0,003 / G3 +0,020 / G4 +0,014), JIST +0,143,
   SeqVLAD +0,136, sVPR (F57–F59, F66, F68).
3. Cấu trúc thắng học khi cùng dữ liệu 18/19 dataset (F60): thông điệp "hiệu quả dữ liệu" rõ.
4. Chẩn đoán cơ chế: nút thắt là bằng chứng phụ thuộc (oracle 2×2 F32, D3 F56), lý thuyết T1 β∞ = (1−ρ)/(1+ρ) đúng 7/9
   (F31) và 38/38 cho descriptor chuỗi (F61).

**Vì sao chưa A\* (đọc như reviewer CVPR/RSS):**
| # | Lỗ hổng | Mức nặng |
|---|---|---|
| R1 | "HMM cho VPR có từ 2014–2019 (Doan ICCV'19, SeqSLAM, Newson & Krumm). Đóng góp là kỹ thuật + đánh giá, không có nguyên lý mới." V1/T2 có prior art. | Chặn |
| R2 | Trên descriptor mạnh, lợi tuyệt đối nhỏ (G1 +0,003, G4 MegaLoc +0,006): "bài toán đã bão hoà". | Nặng |
| R3 | Luận đề "evidence, not inference" mới là chẩn đoán; chưa có phương pháp nào biến bằng chứng ít phụ thuộc thành độ chính xác (V9-4 bước 2 NO-GO). | Nặng |
| R4 | Mọi calibration cùng tuyến, có nhãn query (25 % là đủ, nhưng chưa 0 nhãn). | Vừa |
| R5 | Quay lại / ngoài bản đồ (KITTI) chưa giải. | Vừa |
| R6 | Đơn vị thống kê: khối 50 frame trong ít traversal; 3/4 tập xác nhận là Boreas. | Vừa |

**Kết luận:** muốn lên A\* cần MỘT trong hai: (a) một phương pháp mới có nguyên lý, sinh ra từ chẩn đoán "phụ thuộc
bằng chứng", vượt H35v4 trên tập chưa thấy ở chế độ khó; hoặc (b) một định luật định lượng được kiểm chứng
(lợi ích = f(độ phụ thuộc)) đủ mạnh để thành đóng góp lý thuyết. Hiện có (b) một phần (T1), chưa có (a).

## 2. Suy luận dẫn hướng (mới, từ dữ liệu V9)

- **I11 — AND sai, OR đúng cho đa trải nghiệm.** V9-4 bước 2 trộn hai bản đồ bằng tích (conditional logit = product of
  experts). Khi một bản đồ lệch điều kiện (g3n casenet: B lỗi 0,51 so với A 0,28) tích kéo cả hai xuống (−0,033). Mô hình
  sinh đúng của "nơi này đã được thấy dưới nhiều điều kiện" là **hỗn hợp** (query giống *một* trong các trải nghiệm),
  tức OR. φ_AB = 0,21 (F63) chỉ được khai thác khi quan sát được phép chọn kênh tốt hơn theo thời gian. HMM làm việc đó tự
  nhiên nếu mở rộng không gian trạng thái (node × trải nghiệm): lọc tự chọn trải nghiệm có dự đoán tốt. → V10-A.
- **I12 — Bản đồ tự hiệu chỉnh.** Lượt lập bản đồ thứ hai đã có pose (đó là cách dựng bản đồ). Nếu hiệu chỉnh H35v4 trên
  "B làm query với A" đủ tốt, thì triển khai KHÔNG cần traversal query có nhãn. → V10-B, trả lời R4.
- **I13 — Lợi ích còn lại nằm ở ô khó.** Ô gần trần (Boreas SALAD 0,9985) không phân biệt được phương pháp; A\* phải báo
  mức giảm lỗi tương đối và đánh vào đêm / mùa / tuyến mới (I7 giữ nguyên).

## 3. Danh mục 32 ý tưởng (có chọn lọc; ★ = chạy đêm nay)

Cột "Cổng" là điều kiện đi tiếp; mọi pilot chỉ dùng calibration.

### A. Biến bằng chứng ít phụ thuộc thành độ chính xác (trả lời R3, lõi luận đề)
| # | Ý tưởng | Vì sao | Chi phí | Cổng |
|---|---|---|---|---|
| A1 ★ | **HMM đa trải nghiệm (OR, tăng trạng thái node × bản đồ)**: xen kẽ A và B đã căn hàng thành bản đồ 2M nút; kernel chuyển tiếp chứa cả hai bản sao cùng vị trí | I11; dùng nguyên E53 nên sạch | CPU, 96 job | addendum C V10-A |
| A2 | A1 "dính" (switching ε nhỏ, ε chọn trên calibration) thay vì chuyển tự do | Khi điều kiện ổn định trong chuỗi, giữ kênh tốt lâu hơn | cần sửa kernel | A1 GO |
| A3 | A1 với K = 3–5 trải nghiệm (boreas:all có 19 traversal) | Lợi kỳ vọng tăng theo K nếu φ thấp | CPU, bộ nhớ ×K | A1 GO |
| A4 | Chọn trải nghiệm theo marginal likelihood của bộ lọc (Bayes model evidence) mỗi đoạn | Nguyên lý, rẻ, giải thích được | thấp | A1 GO |
| A5 | OR trên descriptor (mixture of descriptor experts) thay cho U1 (AND) | U1 chỉ "không hại" (H46); OR có thể cứu ô đêm | trung bình (khác chiều → emission riêng) | A1 GO |
| A6 | Lý thuyết: lợi ích của tổ hợp K kênh = f(φ_AB, φ_t, độ chính xác) — mở rộng T1 sang đa kênh (GLS / số quan sát hiệu dụng) | Phần lý thuyết cho A\* | giấy + mô phỏng | dự đoán đúng hướng ≥ 2/3 ô |
| A7 | Đo φ giữa descriptor (netvlad↔megaloc…) như V9-4 bước 1 | Biết nguồn nào giải tương quan | rất rẻ | — (chẩn đoán) |
| A8 | Bằng chứng "khác loại": query ở độ phân giải / crop khác (GPU) và đo φ | Nguồn mới không cần bản đồ thứ hai | GPU 2 h | φ ≤ 0,5 φ_t |

### B. Hiệu chỉnh và triển khai (trả lời R4, R6)
| # | Ý tưởng | Vì sao | Chi phí | Cổng |
|---|---|---|---|---|
| B1 ★ | **Hiệu chỉnh 0 nhãn query** (lượt bản đồ B làm calibration) | I12, reviewer #6 | CPU, cùng đợt | addendum C V10-B |
| B2 | Hiệu chỉnh chéo tuyến (calibration từ dataset khác cùng descriptor, empirical Bayes) | Chuyển giao (P6 ngây thơ thất bại) | thấp | không thua > 0,01 |
| B3 | Bootstrap theo traversal + mô hình hiệu ứng ngẫu nhiên (thay khối 50 frame) cho mọi claim | R6 | phân tích | — |
| B4 | Báo mức giảm lỗi tương đối + đường cong theo độ khó (single R@1 decile) | R2, I13 | phân tích | — |
| B5 | G5 ngoài Boreas: Oxford Radar 2019 / KITTI-360 / NCLT còn lại; khoá trước | Tập xác nhận cho thành phần mới | GPU 3–4 h | chọn từ pose |

### C. Mô hình trạng thái và quyết định
| # | Ý tưởng | Vì sao | Chi phí | Cổng |
|---|---|---|---|---|
| C1 | Trạng thái "lost / ngoài bản đồ" có tái khởi động toàn cục (KITTI quay lại) | R5 | trung bình | KITTI > +0,02 |
| C2 | Junction từ chính posterior (revisit phát hiện online) | R5 | trung bình | như C1 |
| C3 | Abstain có hiệu chỉnh (selective prediction curve) làm metric thứ hai | robot cần "biết khi sai" (H44) | rẻ | — |
| C4 | Cam kết T2 theo rủi ro tổng chuỗi (budgeted) | mở rộng T2 | rẻ | ≥ T2 |
| C5 | Fixed-lag tự chọn theo bất định | thay lag cố định | rẻ | ≥ lag 2 |

### D. Bằng chứng mới từ ảnh (GPU)
| # | Ý tưởng | Vì sao | Chi phí | Cổng |
|---|---|---|---|---|
| D1 | Hình học thưa chỉ ở frame có xung đột A/B (A1 + VoI) | gộp hai nguồn | GPU | > A1 |
| D2 | Re-rank top-K bằng foundation matcher (RoMa/MASt3R) có cổng NetVLAD | P10 chỉ NetVLAD | GPU nặng | c1–c3 P10 |
| D3 | Descriptor ngữ nghĩa (đêm: đèn, biển báo) làm kênh OR | ban đêm | GPU | φ thấp |
| D4 | Ảnh xoay / lật (TTA) làm kênh | rẻ nhất trong D | GPU 1 h | φ ≤ 0,5 φ_t |

### E. Học có kiểm soát (sửa V9-3)
| # | Ý tưởng | Vì sao | Chi phí | Cổng |
|---|---|---|---|---|
| E1 | Emission học có dừng sớm trên dataset giữ riêng, rank thấp (k ≤ 32) | V9-3 quá khớp | CPU 1 ngày | > H35v4 2/3 |
| E2 | Học chỉ τ, β theo đặc trưng frame (meta-calibration) | ít tham số | rẻ | NLL −, R@1 ≥ |
| E3 | Học trọng số trải nghiệm A1 (thay vì đều) | nếu A1 GO | rẻ | > A1 |

### F. Bài báo và khẳng định (không thí nghiệm mới)
| # | Ý tưởng |
|---|---|
| F1 | Bài 1 RA-L/ICRA: F57–F60, F66, F68 |
| F2 | Hình "phụ thuộc → lợi ích": φ_t, ρ̂, T1 trên 21 dataset |
| F3 | Pareto tính toán (V9-9) |
| F4 | Mã nguồn + benchmark "calibrated sequential VPR" (8 tập xác nhận) làm đóng góp cộng đồng |

### Không làm (đã có bằng chứng âm)
MBR / BMA / switching họ; AR mới; tự chỉnh τ/β; U1 không cổng; cổng theo ô cho descriptor mạnh; luật hồi quy gain.

## 4. Đêm 04→05/12: triển khai (dừng cứng 23:50 UTC = 6:50 sáng VN)

| Việc | Nơi chạy | Tài khoản | Ước tính |
|---|---|---|---|
| V10-A or2 + V10-B zl: 96 job (22 ô × 2–3 fold × 2 nhánh) | `plan.py --eps 0 --l4`: ô boreas:all (nặng) lên VM 48 vCPU của phiên L4×4, ô nhẹ lên CPU 4 vCPU | cả 30 tài khoản theo thứ tự ưu tiên | 1,5–3 h wall |
| Chấm điểm theo luật khoá, báo cáo `research/reports/V10_MEXP.md` | local | — | 10 phút |
| Nếu A1 GO: A3 (K=3) và A2 (dính) cùng hạ tầng | Kaggle CPU / L4 VM | như trên | 2 h |
| Việc GPU còn dở V9 (UniPR-3D 3 ô) — agent thứ 2 | RTX PRO 6000 → L4×4 → T4×2 (ngắt nếu 10 phút không output, 3 lần mỗi tầng; `gpu_dispatch.py`) | không dùng acc29 | 1–2 h |

Quy tắc: tối đa 2 agent; local chỉ code + test + ≤ 2 ô kiểm; chạy lại y hệt khi lỗi; commit + push sau mỗi mốc.
