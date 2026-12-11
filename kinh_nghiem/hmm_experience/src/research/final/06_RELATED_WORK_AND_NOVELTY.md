# 06 — Công trình liên quan và tính mới

*Nguồn đã kiểm ngày 30/11 có liên kết trong `research/LITERATURE.md`; tình trạng xác minh ghi rõ từng dòng. Chưa đọc toàn văn
mọi bài: các dòng "đã kiểm" chỉ xác nhận phần tóm tắt / thông tin xuất bản.*

| Công trình | Phương pháp | Loại bằng chứng | Suy luận theo thời gian | Hạn chế chính | Khác biệt so với dự án |
|---|---|---|---|---|---|
| Hansen & Browning, IROS 2014 | HMM + Viterbi trên ma trận similarity, ràng buộc vận tốc | ngoại quan | Viterbi (offline) | vận tốc cố định | dự án: lọc online có hiệu chỉnh, trọng số theo phụ thuộc, vận tốc ẩn có quan sát |
| Doan et al., HM⁴ (RA-L) | HMM lọc trên chuỗi query, bộ nhớ hai tầng | ngoại quan | forward (online) | không có trọng số phụ thuộc / vận tốc | — |
| Hausler et al., Multi-Process Fusion (RA-L 2019) | HMM gộp nhiều phương pháp xử lý ảnh, độ dài chuỗi động | nhiều descriptor | Viterbi | gộp không hiệu chỉnh xác suất | dự án đưa *hình học* vào cùng HMM dưới dạng LLR hiệu chỉnh |
| Badino, Huber, Kanade, IV 2011 / ICRA 2012 | bộ lọc Bayes rời rạc trên bản đồ topometric | đặc trưng ảnh | forward | không có calibration / phụ thuộc | prior art cho "lọc Bayes dọc tuyến" |
| Stenborg, Sattler, Hammarstrand, 3DV 2020 | bộ lọc Bayes gộp giả thuyết retrieval + quỹ đạo, rồi định vị 6DoF | retrieval + hình học | lọc | — | **prior art trực tiếp cho M5** (HMM chọn vùng cho PnP) |
| SeqSLAM, SMART, Vysotska & Stachniss | so khớp chuỗi không xác suất | ngoại quan | cửa sổ | không có xác suất / vận tốc thay đổi | baseline (có bản calibrated, A44) |
| JIST, SeqVLAD, SeqNet, Delta descriptors | descriptor chuỗi học được | ngoại quan | gộp cửa sổ | huấn luyện trên MSLS, kém khi vận tốc đổi | dự án: HMM trên frame descriptor thắng gộp đã học (F20, F28) |
| Bissiri et al. 2016; Miller & Dunson 2019 | Bayes tổng quát / coarsening (tempering) | — | — | lý thuyết chung | dự án: ước lượng ρ̂ không nhãn và dự đoán β* (F31) |
| Yao et al. 2018 (stacking); Raftery et al. 2010 (DMA); Blom & Bar-Shalom (IMM) | gộp mô hình | — | — | — | dùng trong bộ chọn v2 (E38) |

## Đánh giá tính mới (không tuyên bố quá mức)

| Đóng góp ứng viên | Mức | Lý do |
|---|---|---|
| HMM trên node bản đồ, lọc Bayes theo tuyến | **không mới** | Hansen 2014, Badino 2011, HM⁴ |
| HMM chọn ứng viên cho 6DoF (M5) | **không mới** | Stenborg 2020 |
| Định lượng lan truyền bằng chứng hình học qua HMM dưới **giao thức công bằng cùng ngân sách**, trên 5 dataset (F33) | đóng góp phân tích | chưa tìm thấy so sánh tách nhánh như vậy (2 truy vấn, chưa đủ để khẳng định) |
| **Value of information** chọn frame để kiểm hình học trong HMM: 1/3 lời gọi matcher, 93–100 % lợi ích trên 3/5 dataset | **ứng viên mới** | chưa tìm thấy; cần tìm kiếm có hệ thống trước khi claim |
| Lý thuyết T1: β∞ = (1−ρ̂)/(1+ρ̂) với ρ̂ đo từ dữ liệu dự đoán β tối ưu trên dữ liệu vận tốc đều (F31) | ứng viên (phân tích) | tempering là lý thuyết chung; phần mới là liên hệ định lượng với VPR |
| Chẩn đoán "nút thắt là cấu trúc phụ thuộc của emission" (oracle 2×2, F32) | kết quả phân tích | thiết kế oracle-swap là chuẩn |
| Bộ chọn v2 (cross-fit + chặn R@1) | **không phải đóng góp** | không hơn v1 (F36) |
| Stacking các họ HMM (S4) | ứng dụng, không mới về phương pháp | Yao et al. 2018; lợi ích nhỏ nhưng có ý nghĩa: NLL −0.038 (F36) |
| Benchmark 21 dataset + bản đồ chế độ với thống kê cụm, tập xác nhận khoá trước | đóng góp thực nghiệm | F35, F30 |

## Cách tổ chức paper đề xuất (xem `08_PAPER_OUTLINE.md`)

Đặt trọng tâm vào khung **"HMM hiệu chỉnh + bản đồ chế độ + lan truyền bằng chứng thưa"**, với hai kết quả phân tích:

- lý thuyết phụ thuộc (T1, F31);
- chẩn đoán emission (F32).

Không claim mới cho phần lọc Bayes hay 6DoF.
