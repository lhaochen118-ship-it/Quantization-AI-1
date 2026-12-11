# Vòng tự động đêm 01/12 → 9h sáng 02/12 (giờ Việt Nam)

Yêu cầu của người dùng (01/12, 22:45 giờ VN): tự động code → chạy → đọc kết quả → nghĩ thêm ý tưởng / thí nghiệm / hướng
phát triển → code → chạy, không cần hỏi ý kiến; hết token do giới hạn 5 giờ thì tạm dừng, khi reset thì tự chạy tiếp; đến
9h sáng (giờ VN) thì tự dừng, trừ khi người dùng cho phép làm tiếp. Lịch: tác vụ hẹn giờ mỗi giờ (23:17 → 08:17 giờ VN) gọi lại
phiên này, và một tin dừng lúc 09:00 giờ VN (02:00 UTC). Mọi quy tắc của PROTOCOL giữ nguyên: không chỉnh tham số trên test,
pilot chỉ trên calibration, giả thuyết mới phải khoá trước khi xem dữ liệu xác nhận.

## 1. Đã có khi bắt đầu vòng

- **W6a (E53, 173/173 ô):** R0 khớp 153/153. Kết luận dev chính thức: H39 (V1, bằng chứng cạnh) **đạt**, H42 (T2, cam kết
  thích nghi) **đạt**; H40 (U1), H41 (T1), H43 (S1), H45 (S3) **không đạt** (`research/reports/E53_STATS.md`, F45).
- **W9 (thang ablation, từ kết quả đã lưu):** ảnh đơn → HMM kernel cố định +0,119 R@1 → H35 +0,010 → +V1 +0,002 → trễ 2 frame
  +0,013; phương pháp nhân quả hơn ảnh đơn +0,143 [+0,116; +0,169] trên 126 ô dev, 20/21 dataset dương, không dataset âm.
- **W7 vòng 1:** X1 đạt (bộ phát hiện lỗi xa AUROC ≥ 0,9 trên 8/10 ô); C3, U3, W1 không đạt.

## 2. Ý tưởng mới trong vòng và lý do

| Mã | Ý tưởng | Vì sao (từ kết quả nào) | Trạng thái |
|---|---|---|---|
| H46 | **U1 có cổng**: chỉ dùng emission hợp nhất khi NLL out-of-fold trên calibration tốt hơn descriptor tốt nhất | H40 thất bại vì U1 làm hại vài ô (nord-tw s2 −0,007, 4s, nclt); trên dev (khám phá) cổng loại hết mọi ô âm (tệ nhất −0,0006), tổng +0,0018 | **khoá trước** (PROTOCOL v4 addendum A1, `864bcdf`) trước khi đọc W6b; kiểm trên tập xác nhận v3 |
| X3 | **Bỏ phiếu trắng theo bộ phát hiện**, ngưỡng chọn bằng Learn-then-Test (cận Clopper–Pearson của tỉ lệ lỗi xa ≤ 0,02) | H45 (bỏ phiếu theo kích thước tập conformal) chỉ đạt 2/21; X1 cho thấy bộ phát hiện tách lỗi xa rất tốt | pilot 20 ô (w7x); 4s2 NetVLAD: cam kết 69 % với lỗi xa 0,4 % (độ tin cậy thuần: 0 %) |
| T3 | **Cam kết thích nghi theo bộ phát hiện** thay vì theo độ tin cậy cục bộ (T2) | H42 đạt; bộ phát hiện có thể chọn thời điểm cam kết tốt hơn | pilot 20 ô (w7y) |
| X4 | **Neo lại bộ lọc khi bộ phát hiện báo lỗi** (trộn niềm tin với posterior ảnh đơn hoặc phân bố đều) | hướng "phục hồi khi khoá sai" bị hạ vì ít lỗi tự tin; bộ phát hiện bắt được cả lỗi không tự tin | pilot 20 ô (w7z); 4s2 NetVLAD: xấu hơn (−0,004 R@1) |
| X2 | **Tự hiệu chỉnh τ/β không nhãn** cho emission phổ quát (LODO) | P3 gần đạt; khoảng cách NLL do không fit lại nhiệt độ | 1 VM L4 (w7x), `w7_x2.py` (agent phụ) |
| B13–B15 | Baseline chuỗi: MPF, Doan HMM, backend CaseVPR | so sánh công bằng trên đúng 152 ô E53 | B14 (w8d) gần xong, B13 (w8c) đang chạy, B15 (w8e) chờ |

## 3. Sự cố và cách xử lý

- **Giới hạn tốc độ API của Kaggle (16:05 UTC):** 6 bộ điều phối cùng thăm dò → Kaggle giới hạn theo IP; bộ phân tích trạng
  thái cũ đọc chữ "error" trong thông báo giới hạn thành "kernel lỗi" và đẩy lại 9 phiên. Đã sửa (`1ebee95`): chỉ đọc đúng dòng
  `has status "KernelWorkerStatus.X"`; thêm cổng dùng chung giữa các tiến trình (≥ 1,5 s giữa hai lệnh API, nghỉ 90 s chung khi
  bị giới hạn). Script khôi phục theo dõi lại phiên gốc còn chạy và xoá bản trùng.

## 4. Quy tắc quyết định cho bước tiếp theo (đặt trước khi có kết quả)

- X3 đạt nếu bộ phát hiện đạt mục tiêu (lỗi xa ≤ 0,02, cam kết ≥ 0,8) trên ≥ 2/3 dataset dev của pilot **và** nhiều hơn độ tin
  cậy thuần → viết PROTOCOL v5 (H47) với tập xác nhận v4 chưa từng dùng: 7 traversal Oxford còn lại (43 − 29 đã dùng), Boreas
  28–29, nord-tw seed mới; chạy một lần.
- T3 đạt nếu lợi thế T3 − T2 > 0 trên ≥ 2/3 dataset và trung bình > 0 → đưa vào PROTOCOL v5 cùng X3.
- X4 đạt nếu ΔR@1 > 0 và ΔNLL ≤ 0 trên ≥ 2/3 dataset; nếu không → dừng hướng này (ghi kết quả âm).
- X2: theo quy tắc trong `w7_x2.py` (đóng ≥ 50 % khoảng cách trên ≥ 11/16 ô).

## 5. Kết quả (cập nhật 17:00 UTC)

| Mã | Kết quả (calibration, [P]) | Quyết định |
|---|---|---|
| X3 | bộ phát hiện đạt mục tiêu trên 3/10 dataset (bằng độ tin cậy thuần); ở ô khó cam kết nhiều hơn hẳn với cùng rủi ro (CMU NetVLAD 83 % / 2,1 %, MSLS NetVLAD 46 % / 1,1 %); nhưng cận Learn-then-Test theo frame bị vượt trên 5/20 ô (frame trong cùng chuỗi tương quan) | **không đạt** → dừng; nếu làm lại cần kiểm soát rủi ro theo cụm (chuỗi) |
| X2 | 0/16 ô đạt; NLL frame cải thiện ở vài ô, R@1 của HMM không thu hẹp được | **không đạt** → dừng |
| X4 | 4/10 dataset; trung bình ΔR@1 +0,0005, ΔNLL −0,029; chỉ giúp khi lỗi xa nhiều (MSLS NetVLAD +0,042) | **không đạt** → dừng |
| T3 | T3 − T2 > 0 trên 7/10 dataset, trung bình +0,0016 | **đạt cổng pilot** → PROTOCOL v5 / H47 (khoá `d3f92b3` trước khi chạy), tập xác nhận v4 mới (7 traversal Oxford chưa dùng, Boreas 28–29, seed time-warp mới); đợt W10 đang chạy |
| B14 | Doan HMM trên 152 ô: H35v4 hơn +0,116 R@1 [+0,092; +0,140], 19/1/0 dataset | báo cáo `research/reports/W8_COMPARE.md` |

Tăng tốc (D28): phiên nuScenes của W6b chạy > 2 giờ trên 4 vCPU → chạy song song bản sao trên 1 VM L4 (48 vCPU, cùng commit
`f126dbb`), lấy bản nào xong trước (kết quả tất định giống hệt), bản còn lại bị xoá.
| X3b | cận rủi ro bootstrap theo cụm: lỗi xa thực tế ≤ 0,02 trên 17/20 ô (cần ≥ 18/20); cam kết trung bình 0,788 vs 0,750 của độ tin cậy; ô khó: CMU NetVLAD 82 % vs 16 %, MSLS NetVLAD 42 % vs 6 % | **không đạt** (tính hợp lệ) → dừng hướng X3; nguyên nhân: quá ít đơn vị calibration mỗi fold (khác biệt giữa các chuỗi lớn hơn cận) |
| H47 (T3, xác nhận v4) | T3 − T2 > 0 trên 2/4 dataset (nord-tw, nordseg1-tw), âm nhẹ trên Oxford/Boreas mới; gộp +0,0045 [−0,0013; +0,0103]; trên dev 10/10 dương (+0,0065) | **không được ủng hộ** (ghi như đã thực hiện): T3 chỉ giúp với descriptor yếu (NetVLAD), không giúp với descriptor mạnh |
| C4 / C4b (E53 trên xác nhận v4) | không kém ảnh đơn trên 17/17 ô, tốt hơn trên mọi ô; gộp +0,189 [+0,066; +0,312] | **được ủng hộ** — phương pháp cuối tái lập trên dữ liệu hoàn toàn mới |
| E56 (U1 + V1, khám phá) | V1 không thêm gì trên U1 (+0,000, 0/16/0); bản có cổng +0,0017 so với H35v4 (d*), không dataset nào âm | không theo đuổi (D34) |
| H48 (T3 có cổng, xác nhận v5) | cổng chọn T3 ở mọi ô NetVLAD, T2 ở mọi ô SALAD; +0,0070 [+0,0005; +0,0135], không dataset âm | **đạt** (hiệu ứng nhỏ; biến thể T3 thứ hai; v5 chỉ Oxford là dữ liệu thật mới) → D35 |

Sự cố thêm: A71 (script đẩy lên Kaggle vượt ~1 MiB vì nhúng cả registry → gửi registry rỗng), A72 (E56: tích Q·Rᵀ theo khúc lệch bit → tính một lần
rồi cắt). Hết dữ liệu Oxford chưa dùng (43/43 traversal) — mọi kiểm định đăng ký trước tiếp theo cần dữ liệu mới.
| E57 (khám phá: cần bao nhiêu dữ liệu calibration) | chỉ dùng 25–50 % chuỗi calibration: R@1 như dùng toàn bộ (+0,0003…+0,0006); 10 %: −0,0045 (KTC chứa 0), vẫn hơn ảnh đơn +0,127 | phương pháp bền với ít nhãn calibration (F55) |
