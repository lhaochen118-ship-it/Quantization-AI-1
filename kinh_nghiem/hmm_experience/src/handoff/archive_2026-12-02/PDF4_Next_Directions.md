# PDF 4 — Hướng phát triển tiếp theo (bàn giao v6, 02/12/2026)

**Mục đích:** để một khung chat mới đọc, phản biện và chọn hướng đi. Đây là **đề xuất của agent**, không phải quyết định. Mọi
hướng phải được người dùng duyệt và khoá protocol trước khi chạy (Ops Plan §0.2; `AGENTS.md`).
**Cấu trúc:** **Phần A** = đánh giá và hướng mới sau W6–W14 (v6). **Phần B** = nội dung v5 (01/12) giữ nguyên để đối chiếu;
trạng thái từng hướng B1–B7 của v5 được cập nhật ở A4.
**Đọc kèm:** PDF 1 Phần A (findings F45–F55, hình, bảng cơ chế), PDF 3 (trạng thái, resume), `research/final/11_NOVELTY_V1_T2.md`.

---

# Phần A — v6

## A1. Ta đang ở đâu

- Phương pháp cuối **H35v4** (+ T2, + T3/T2 có cổng, + U1 có cổng) đã **tái lập trên ba tập xác nhận khoá trước** (v3, v4, v5),
  hơn ảnh đơn +0,143 (dev) / +0,189 (v4), hơn 4 baseline chuỗi tái hiện, chạy thời gian thực trên 1 lõi CPU, cần ít nhãn.
- Điểm yếu: (a) đóng góp phương pháp là **tăng dần** (V1 ≈ map matching / TRAIL; T2 ≈ quyết định sớm trong nhận dạng tiếng nói);
  (b) baseline chạy trên **cùng descriptor đã trích**, không phải hệ thống end-to-end SOTA trên ảnh; (c) lợi ích nhỏ khi descriptor
  mạnh bão hoà, bằng 0 ở KITTI; (d) **hết dữ liệu sạch** (Oxford 43/43) — mọi kiểm định mới cần dataset mới.

## A2. Đủ A\* chưa? — đánh giá thẳng thắn

| Venue | Đánh giá | Lý do |
|---|---|---|
| RA-L / IROS / ICRA | **Đủ, nộp được ngay** | hệ thống hoàn chỉnh, 3 lần xác nhận đăng ký trước, 4 baseline cùng ô, ablation, runtime, conformal |
| T-RO | Có thể sau 1 vòng nữa | cần so SOTA end-to-end + chuyển giao giữa dataset + robot / dữ liệu thật mới |
| CVPR / ICCV / ECCV / RSS (A\*) | **Chưa** | reviewer A\* cần một ý tưởng nguyên lý mới tạo khác biệt lớn trên descriptor mạnh, chế độ khó; ta có tổ hợp các phần đã biết, lợi ích trên MegaLoc/SALAD +0,03–0,08 |

**Đường tới A\* (cần đủ cả 3):**
1. **So sánh SOTA end-to-end trên ảnh** (CaseVPR đầy đủ, JIST, SeqVLAD/SeqNet học, TRAIL nếu có code) — bắt buộc.
2. **Một thành phần mới có nguyên lý** — ứng viên tốt nhất: *HMM Mealy học được* (bằng chứng cạnh / chuyển tiếp học từ (Δq, Δr),
   chuyển giao không nhãn giữa dataset) hoặc *kiểm soát rủi ro theo chuỗi có bảo đảm* (A3 N2, N3).
3. **Dữ liệu xác nhận mới / robot thật**, nhất là chế độ khó (quay lại, ngoài bản đồ, mùa / đêm với descriptor mạnh).

Lời khuyên: **viết bài RA-L/IROS ngay từ kết quả hiện có** (song song), dùng hướng N1–N3 cho bài A\* / T-RO tiếp theo.

## A3. Hướng mới đề xuất (xếp theo giá trị kỳ vọng / chi phí)

| # | Hướng | Vì sao (bằng chứng) | Chi phí | Cổng quyết định gợi ý |
|---|---|---|---|---|
| N1 | **So SOTA end-to-end** (CaseVPR full, JIST, SeqNet học trên ảnh) | baseline hiện tại chỉ dùng descriptor (W8); reviewer sẽ hỏi | GPU T4/L4, 1–2 ngày | ours ≥ SOTA trên ≥ 2/3 dataset khó |
| N2 | **Bằng chứng cạnh học được** (Mealy HMM học: MLP nhỏ trên (Δq, r_j − r_i), huấn luyện leave-one-dataset-out) | V1 dạng đóng đạt H39 (+0,030 ở tốc độ thay đổi); TRAIL cho thấy học được thì mạnh hơn; ta có khung xác suất + conformal | CPU / 1 GPU | LODO: > V1 trên ≥ 2/3 dataset, không dataset âm |
| N3 | **Kiểm soát rủi ro theo chuỗi** (đơn vị = chuỗi; conformal / LTT phân tầng; bỏ phiếu trắng có bảo đảm) | X3/X3b: bộ phát hiện tách lỗi xa tốt (CMU NetVLAD 82 % cam kết vs 16 %) nhưng cận theo frame vỡ | rẻ (từ kết quả đã lưu) + dữ liệu nhiều chuỗi | cận giữ trên ≥ 18/20 ô **và** cam kết > T2 |
| N4 | **Tự hiệu chỉnh không nhãn bằng nhãn giả từ HMM làm mịn** | E57: 25 % calibration đủ, 10 % chỉ −0,0045 → thử 0 nhãn: dùng posterior làm mịn độ tin cậy cao làm nhãn | rẻ | 0 nhãn ≥ 10 % nhãn trên ≥ 2/3 dataset |
| N5 | **Chế độ khó: quay lại / ngoài bản đồ** (KITTI, loop) | KITTI +0; C3, W1 thất bại → cần mô hình topo khác (đồ thị nhiều nhánh, trạng thái "mới") | trung bình | > ảnh đơn trên KITTI ≥ +0,02 |
| N6 | **Dữ liệu mới + robot thật** | Oxford hết; cần cho mọi kiểm định đăng ký trước | thu thập / tải | — (điều kiện cần) |

**Không nên làm tiếp (bằng chứng đã đủ):** X2 (tự chỉnh τ/β), X4 (neo lại), U1 không cổng, V1 trên U1 (E56 = 0), trễ cố
định như đóng góp chính (H41), tập conformal nhỏ như claim (H43).

## A4. Trạng thái các hướng B1–B7 của v5

| v5 | Đã làm | Kết quả |
|---|---|---|
| B1 nhiều descriptor trong emission | U1 (E53), U1 có cổng (H46) | không cổng không đạt; **có cổng đạt** (F45, F52) |
| B2 emission học / chuyển giao | X2 (chỉ τ/β, không nhãn) | không đạt; phần "học" chưa làm → N2/N4 |
| B3 trộn mô hình online | chưa (H35v4 stacking offline) | còn mở |
| B4 hình học VoI | không thêm | còn mở (bài robotics) |
| B5 quay lại / ngoài bản đồ | C3 (AR reset KITTI) | không đạt → N5 |
| B6 trạng thái dưới nút | W1 | không đạt → dừng |
| B7 SOTA chuỗi | B12–B15 trên descriptor | ours hơn cả 4; end-to-end còn thiếu → N1 |

## A5. Câu hỏi mở cho khung chat tiếp theo (tự phản biện)

1. Lợi ích HMM giảm khi descriptor mạnh: đó là giới hạn bản chất (ít lỗi để sửa) hay do emission chưa hiệu chỉnh tốt cho
   descriptor mạnh? (gợi ý: đo khoảng trống oracle trên MegaLoc riêng.)
2. V1 chỉ giúp ở tốc độ thay đổi: có nên biến V1 thành mô hình vận tốc dựa trên ảnh (optical-flow toàn cục) thay vì cos?
3. Có thể có bảo đảm lý thuyết cho T2 (độ trễ kỳ vọng vs xác suất lỗi, kiểu SPRT) không — đó sẽ là phần "nguyên lý" cho A\*?
4. Dataset nào còn sạch cho PROTOCOL v6? (gợi ý: các phiên NCLT / Boreas / 4Seasons chưa dùng, SFU Mountain, Pittsburgh 250k
   chuỗi; kiểm `research/reports/` và `hmmloc/data.py` trước).

---

# Phần B — nội dung v5 (01/12/2026, giữ nguyên)


## 1. Ta đang ở đâu (một đoạn)

Đề tài đã có:

1. **Một phương pháp an toàn, đã xác nhận:** H35, stacking 9 họ HMM + chặn M0. Trên dữ liệu chưa thấy nó không thua ảnh đơn; NLL tốt hơn v1.
2. **Một benchmark nghiêm ngặt:** 21 dataset, khoá trước, bootstrap cụm, hai tập xác nhận.
3. **Ba kết quả phân tích có giá trị:**
    - T1: β∞ = (1−ρ̂)/(1+ρ̂);
    - oracle 2×2: nút thắt ở emission;
    - lan truyền hình học dưới giao thức công bằng.

Đề tài **chưa** có một đóng góp phương pháp mới đủ mạnh. Mọi cải tiến mô hình trong đợt này cho R@1 thay đổi ≤ 0.01 so với v1:

- AR: NLL tốt hơn, R@1 không đổi;
- HUB: không có lợi;
- selector: chọn cứng không hơn, stacking chỉ +0.004–0.007.

Khoảng cách giữa H35 và "oracle emission" (83–99 % lỗi còn lại) cho thấy dư địa lớn **nằm ở bằng chứng (emission), không nằm ở mô hình chuyển động hay bộ chọn**.

## 2. Đánh giá venue thẳng thắn

| Venue | Khả năng với kết quả hiện có | Điều kiện |
|---|---|---|
| RA-L / ICRA / IROS | **Khả thi ngay** nếu viết tốt: bài phân tích + benchmark + H35 + T1 + oracle + hình học công bằng | So thêm ≥ 1–2 phương pháp chuỗi hiện đại (HM⁴ hoặc MPF; SeqNet) |
| T-RO | Khả thi nếu mở rộng | thêm chuyển giao giữa dataset, off-map v2, 6DoF chính thức |
| CVPR / ICCV / ECCV / RSS (A\*) | **Chưa** | Cần một đóng góp phương pháp tạo khác biệt lớn trên **descriptor mạnh, chế độ khó**, so với SOTA chuỗi, kèm lý thuyết |

Đính chính một nhận định trước (xem PDF 1 §8):

- Với SALAD/MegaLoc, H35 vẫn tăng trung bình +0.06–0.08 R@1 so với ảnh đơn và lấp 41–48 % khoảng trống.
- Trên các ô khó (ảnh đơn < 0.85) mức tăng là +0.10–0.19.
- Vì vậy rào cản A\* **không phải** "HMM vô dụng với descriptor mạnh". Rào cản là: (a) thiếu tính mới về phương pháp; (b) thiếu so sánh với SOTA chuỗi; (c) nhiều dataset dễ đã bão hoà.

## 3. Nguyên tắc chọn hướng (rút từ bằng chứng)

1. **Thêm thông tin mới vào emission**, không lọc lại cùng tín hiệu (I3).
    - AR/IA/tempering sửa *độ tin cậy*.
    - Chỉ thông tin mới (hình học, descriptor khác kiến trúc, ngữ cảnh) sửa *thứ hạng*.
2. **Thích nghi online thay vì dự đoán offline** (I5, H27 thất bại).
3. **Trung bình hoá, không chọn cứng**, khi calibration ít (I4).
4. **Đo trên ô khó với descriptor mạnh** (PDF 1 §8), vì đó là nơi reviewer A\* quan tâm.
5. **Khoá tiêu chí trước, có tập xác nhận mới, có tiêu chí dừng.**

## 4. Các hướng, xếp theo giá trị kỳ vọng / chi phí

Ký hiệu: **ΔR@1 kỳ vọng** là phỏng đoán của agent dựa trên dư địa đo được, không phải kết quả.

### B1. Ghép nhiều descriptor trong emission, trọng số theo độ phụ thuộc ("T1 nhiều chiều") — **ưu tiên 1**

- **Ý tưởng:**
    - Mỗi descriptor k cho một LLR l_t^k(j). Emission ghép là Σ_k w_k l_t^k(j).
    - Trọng số w = β · Σ⁻¹ 1, với Σ là ma trận hiệp phương sai của phần dư LLR (cùng frame giữa các descriptor + tự tương quan theo thời gian).
    - Đây là tổng quát hoá T1 sang nhiều nguồn: composite likelihood với trọng số tối ưu, kiểu "best linear unbiased combination". Tất cả ước lượng trên calibration.
- **Vì sao:**
    - Oracle 2×2: bằng chứng độc lập cùng độ chính xác làm HMM gần hoàn hảo.
    - Pilot B1 (calibration): trần "ít nhất một descriptor đúng" cao hơn descriptor tốt nhất +0.18 (4s2), +0.12 (4s3), +0.04 (CMU), +0.03 (MSLS).
    - Nhưng ghép đều thì không thắng; SALAD~MegaLoc tương quan 0.37–0.96 (calibration). Vậy trọng số theo phụ thuộc là chỗ có thể đóng góp.
- **Giả thuyết đề xuất (H39):** trên tập ô khó (single < 0.9 với descriptor mạnh), HMM với emission ghép trọng số Σ⁻¹ hơn H35 trên descriptor tốt nhất (chọn trên calibration) ≥ +0.02 R@1 gộp DL, CI loại 0. Đồng thời phải hơn ghép đều và hơn ghép trọng số theo độ chính xác.
- **Thí nghiệm:**
    - E53 trên các dataset có ≥ 3 descriptor (4s ×3, Brisbane, CMU, RobotCar, MSLS, Oxford, Nordland, Boreas, NCLT).
    - Baseline bắt buộc: (a) descriptor tốt nhất + H35; (b) nối descriptor; (c) z-fusion đều; (d) MPF-style (Hausler 2019) nếu chạy được.
- **Chi phí:** CPU, feature bank đã có. Ước lượng 1 đợt kiểu W3 thu nhỏ: ~60–80 ô × (E52 + 20 %), ~120–150 phút wall trên 4–6 tài khoản. Không cần GPU.
- **Tiêu chí dừng:** nếu pilot calibration cho thấy Σ⁻¹ không hơn ghép theo độ chính xác ≥ 0.01 trên ≥ 3/5 dataset khó, thì dừng trước khi tốn một đợt.
- **Tính mới:** trung bình–khá.
    - Ghép descriptor và MPF đã có.
    - Phần mới là ghép **có hiệu chỉnh, theo cấu trúc phụ thuộc, có lý thuyết (T1 tổng quát) và giải thích được bằng oracle**.
    - Cần rà soát tài liệu: "composite likelihood weights", "correlated evidence fusion" trong VPR / lọc Bayes.
- **Rủi ro:** descriptor mạnh dùng chung backbone (DINOv2) nên dư địa thật thấp trên RobotCar/Oxford. Giá trị chính có thể nằm ở ghép một descriptor mạnh với một descriptor khác kiến trúc.

### B2. Emission học được, chuyển giao giữa dataset (leave-one-dataset-out) — **ưu tiên 2, tiềm năng A\* cao nhất, rủi ro cao nhất**

- **Ý tưởng:**
    - Thay emission softmax-τ bằng một mô hình nhỏ (GBM/MLP), cho ra LLR đã hiệu chỉnh của "node j đúng" từ đặc trưng của ứng viên: similarity, rank, margin top-1/top-2, độ phân biệt cục bộ của node (hubness, chỉ để làm đặc trưng), nhất quán thời gian, similarity của các descriptor khác.
    - Huấn luyện trên calibration của các dataset **khác** (LODO), áp dụng cho dataset mới mà không cần calibration riêng.
- **Vì sao:**
    - Nhắm thẳng nút thắt aliasing (I3).
    - Bỏ được yêu cầu "calibration cùng tuyến", hạn chế lớn nhất về tính hợp lệ (PDF 1 §11.1).
    - Một mô hình emission phổ quát là câu chuyện mạnh cho A\*.
- **Giả thuyết đề xuất (H40):** emission LODO + HMM ≥ H35 (calibration cùng tuyến) − 0.01 R@1 trên ≥ 80 % dataset (chuyển giao không mất). Và > H35 trên tập ô khó ≥ +0.02.
- **Chi phí:** CPU. Trích đặc trưng ứng viên từ feature bank; huấn luyện GBM vài phút mỗi fold. 1 đợt.
- **Tiêu chí dừng:** LODO kém H35 cùng tuyến > 0.02 trên quá nửa dataset.
- **Rủi ro:** quá khớp theo dataset; lợi ích có thể chỉ ở NLL. Cần thiết kế cẩn thận để không rò rỉ test (chỉ dùng calibration của dataset khác).

### B3. Trộn mô hình online (dynamic model averaging) — **ưu tiên 3, rẻ, củng cố H35**

- **Ý tưởng:**
    - Thay trọng số stacking cố định theo ô bằng trọng số thay đổi theo frame: w_t(m) ∝ w_{t−1}(m)^α · p_m(o_t | o_{1:t−1}).
    - Raftery et al. 2010 (DMA), α là hệ số quên chọn trên calibration.
- **Điều kiện kỹ thuật quan trọng:**
    - p_m(o_t | o_{1:t−1}) chỉ so được giữa các họ nếu emission là **tỉ số likelihood có hiệu chỉnh chung** (LLR M1, l(∅) = 0).
    - Với softmax-τ tempered bởi β khác nhau thì hằng số chuẩn hoá khác nhau, không so được.
    - Vì vậy B3 phải dùng emission LLR cho mọi họ (hoặc cùng β).
- **Vì sao:** chế độ không dự đoán được offline (H27) và có thể đổi giữa các đoạn của một chuỗi (dừng / chạy, đường mới / đường cũ).
- **Giả thuyết (H41):** DMA ≥ H35 về NLL (CI < 0) và không thua R@1 (> −0.005), riêng G1 có ΔR@1 > 0.
- **Chi phí:** CPU, gần như hậu kỳ trên posterior đã tính trong E52 nếu lưu predictive likelihood. Hiện chưa lưu, nên cần chạy lại các họ: 1 đợt.
- **Kỳ vọng:** ΔR@1 nhỏ (≤ 0.01). Giá trị ở độ an toàn và câu chuyện "thích nghi chế độ".

### B4. Hình học chủ động: đường cong ngân sách VoI và Pareto tính toán — **ưu tiên 4 (rẻ), tốt cho bài robotics**

- **Bước 0 (vài phút, dữ liệu W4 sẵn có):**
    - Đường cong VoI theo ngân sách 0.1 / 0.2 / 0.33 / 0.5 / 0.66 cho 12 ô.
    - Tìm ngân sách nhỏ nhất đạt ≥ 90 % lợi ích dày trên ≥ 2/3 ô. Đây là phân tích mô tả: tiêu chí 0.33 đã trượt, không đổi kết luận.
- **Câu hỏi hệ thống:** descriptor rẻ (NetVLAD) + HMM + hình học thưa có đạt được R@1 của descriptor mạnh (SALAD) với ít tính toán hơn không?
    - Cần đo thời gian thật: descriptor ms/ảnh, matcher ms/cặp (k09 manifest có unit walls).
    - Câu chuyện "suy luận theo ngân sách" hợp với RA-L/ICRA.
- **Giả thuyết (H42):** tồn tại ngân sách VoI ≤ 0.5 mà NetVLAD + HMM + VoI ≥ SALAD single, với ≤ 50 % thời gian GPU, trên ≥ 3/6 dataset.

### B5. Quay lại / ngoài bản đồ (KITTI, G4): null có re-entry + reset AR — **ưu tiên 5**

- Chế độ duy nhất HMM không có lợi, và AR có hại (N6, N22).
- **Thiết kế:**
    - reset AR khi khối lượng null vượt ngưỡng (chọn trên calibration);
    - transition re-entry từ null về mọi node (prior đều hoặc theo retrieval top-k), như kidnapped robot;
    - đây là E50 đã đề xuất.
- **Giả thuyết:** KITTI: H35 + re-entry ≥ SeqSLAM centred − 0.005 và AR không còn hại (NLL ≤ fixed).
- **Chi phí:** CPU nhỏ (KITTI 4 descriptor + NCLT + Oxford): < 1 giờ, 1 tài khoản.
- **Dataset quay lại mới:** cần tìm. Ứng viên cần kiểm: các chuỗi KITTI khác, NCLT nhiều phiên, Boreas có đường lặp.

### B6. Trạng thái liên tục / node con cho lỗi near-miss (E47) — **ưu tiên 6**

- F34: lợi ích giảm khi khoảng cách node tiến tới tolerance. T4.1: near-miss là loại lỗi lớn.
- E47 đã đề xuất (trạng thái (j, δ), emission nội suy). Chi phí CPU vừa.
- Giá trị khoa học trung bình; quan trọng hơn cho triển khai (bản đồ thưa).

### B7. So sánh SOTA chuỗi — **bắt buộc cho mọi bài báo, không phải hướng nghiên cứu**

| Phương pháp | Trạng thái | Việc cần |
|---|---|---|
| SeqSLAM (causal + centred, có bản calibrated) | xong | — |
| JIST, SeqVLAD | xong (out-of-domain) | — |
| HM⁴ (Doan et al.) | chưa | kiểm code công khai; nếu không có thì cài lại theo bài |
| Multi-Process Fusion (Hausler et al. 2019) | chưa | kiểm code; đây là prior art gần nhất cho B1 |
| SeqNet / SeqMatchNet | chưa | GPU, trọng số công khai cần kiểm |
| CaseVPR (2024) | chưa | GPU; kiểm code và giấy phép |

Ước lượng: 1–2 phiên L4x4 + 1 đợt CPU. Phải chạy cùng giao thức (calibration chọn tham số, cùng split, causal/centred tách riêng).

### Không nên làm tiếp (bằng chứng đã đủ)

- Thêm họ chuyển động hoặc mở rộng lưới chuyển động (F32, F37: bậc hai).
- Bộ chọn cứng mới (F36, F43).
- Dự đoán chế độ bằng đặc trưng calibration đơn giản (F38).
- Hubness như emission đứng riêng (F42).
- Claim "VoI gần như miễn phí" (F39).

## 5. Lộ trình đề xuất (có cổng quyết định)

```
Giai đoạn 0 (≤ 1 ngày, CPU cục bộ, không đụng test):
  0a  Pilot B1 trên CALIBRATION: Σ⁻¹ so với trọng số theo độ chính xác so với đều (5 dataset khó)
  0b  Đường cong ngân sách VoI từ dữ liệu W4 (mô tả)
  0c  Rà soát tài liệu có hệ thống: VoI-trong-HMM; ghép bằng chứng tương quan trong VPR; emission học được cho HMM VPR
  0d  Kiểm code công khai: HM⁴, MPF, SeqNet, CaseVPR
  CỔNG 0: B1 đi tiếp nếu 0a đạt tiêu chí dừng; B2 đi tiếp nếu 0c không tìm thấy công trình trùng
Giai đoạn 1 (1 đợt CPU ~2.5 giờ, 4–6 tài khoản): khoá PROTOCOL v4 = B1 (+ B3 nếu dùng chung LLR) + B5
  Tập xác nhận v3: dữ liệu CHƯA dùng (cần chọn, §6)
  CỔNG 1: H39 đạt → B1 là phương pháp chính của bài A*; không đạt → bài RA-L/ICRA với H35
Giai đoạn 2 (1–2 phiên L4x4 + 1 đợt CPU): baseline SOTA (B7) + B2 (nếu cổng 0 cho phép)
Giai đoạn 3: viết bài. Hai bài song song:
  Bài 1 (RA-L/ICRA, sẵn sàng ngay): "Calibrated HMM localisation: when and why it helps" (H35, chế độ, T1, oracle, hình học công bằng)
  Bài 2 (A*, nếu cổng 1 đạt): "Dependence-aware evidence fusion for sequential place recognition" (B1 + T1 nhiều chiều + oracle + B2)
```

**Ước lượng tài nguyên** (từ số đo W1/W3; mô hình chi phí đã kiểm, sai 3 %):

| Hạng mục | Tài khoản | Wall | Ghi chú |
|---|---|---|---|
| Giai đoạn 0 | 0 (cục bộ) | vài giờ | feature bank phải tải lại nếu container mới (~19 GB) |
| Một đợt CPU cỡ W3 | 6 | ~150 phút | đường găng là Boreas (~150 phút với ipar 4); bỏ Boreas thì ~60–80 phút |
| Một phiên L4x4 | 1 (acc25 dự phòng GPU) | 20–60 phút | baseline hoặc hình học thêm |

## 6. Tập xác nhận v3: dữ liệu nào còn "sạch"?

Đã dùng làm xác nhận:

- E49: Oxford:alt, Boreas 8–16, time-warp seed 4/5, nordseg1-tw seed 2, CMU-q2;
- v2: Oxford:alt2, Boreas 16–24, time-warp seed 6/7, nordseg1-tw seed 3.

Ứng viên cho v3 (cần kiểm có trong feature bank hay phải trích mới):

- traversal Oxford còn lại (ngoài alt, alt2 và các traversal E18);
- Boreas traversal ≥ 24 (nếu có);
- time-warp seed mới (8, 9) cho Nordland, 4Seasons;
- tuyến 4Seasons khác (cần GPU trích descriptor);
- dataset mới có ≥ 10 sequence test để tránh few-cluster (A38).

## 7. Câu hỏi mở cho khung chat tiếp theo (nên tự suy nghĩ và phản biện)

1. Đóng góp A\* nên là **phương pháp** (B1/B2) hay **lý thuyết** (T1 nhiều chiều + oracle)? Có thể ghép cả hai thành một câu chuyện "dependence-aware evidence"?
2. Có nên bỏ yêu cầu calibration cùng tuyến (B2) để tăng tính thực tế, chấp nhận mất một phần lợi ích?
3. Nordland/QUT (đồng bộ) có nên loại khỏi bảng chính của bài A\* để tránh bị coi là oracle-like không?
4. Hình học: dừng ở F-matrix 2D–2D hay tiến tới 6DoF chính thức (RobotCar Seasons server)?
5. Có cần GPU để trích descriptor mới khác kiến trúc (CNN thuần như CosPlace-ResNet, MixVPR) cho B1, vì SALAD/MegaLoc trùng lỗi?
6. Ngưỡng ΔR@1 nào đủ thuyết phục reviewer A\* trên ô khó? Agent đề xuất ≥ +0.02 so với H35 và ≥ +0.05 so với SOTA chuỗi.

## 8. Tóm tắt khuyến nghị

1. **Ngay:**
    - giai đoạn 0 (rẻ, không đụng test);
    - bắt đầu viết Bài 1 (RA-L/ICRA) từ `research/final/08_PAPER_OUTLINE.md`.
2. **Nếu cổng 0 thuận:** khoá PROTOCOL v4 với B1 (+ B3, B5) và tập xác nhận v3, chạy 1 đợt CPU.
3. **A\*** chỉ nên nhắm khi H39 đạt trên tập xác nhận mới **và** đã so với ít nhất HM⁴/MPF + một phương pháp chuỗi học được hiện đại.
