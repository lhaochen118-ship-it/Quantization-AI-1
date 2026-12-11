# Kế hoạch V12 — vòng 2 của vòng lặp "đánh giá A\* → ý tưởng → chạy" (04/12/2026, 19:15 UTC)

Nối tiếp `KE_HOACH_V10.md` (vòng 1, 32 ý tưởng) và `KE_HOACH_V11.md` (40 hướng của bản review). Dừng cứng 23:50 UTC.

## 1. Đánh giá A\* sau các kết quả mới (F69, F70)

**Kết luận: vẫn chưa A\*. Bài đã đủ cho RA-L / ICRA / IROS, chưa đủ cho T-RO / IJRR / CVPR.**

Đã vững:
- Luận điểm chính "với cùng dữ liệu, cấu trúc HMM thắng" (F60, F66). H35v4 hơn JIST / SeqVLAD / sVPR / UniPR-3D +0.13 đến +0.18 R@1 với cùng descriptor.
- Tám tập xác nhận đăng ký trước. Tập G4 (NCLT) ngoài Boreas qua 4/4 ô (F68b).

Hai kết quả âm mới làm rõ ranh giới:
- **F69 (or2 NO-GO).** Thêm một "kinh nghiệm" bản đồ chỉ có ích khi bằng chứng ảnh đơn yếu (5/7 ô yếu dương). Khi posterior đã sắc thì nó có hại (11/13 ô mạnh ≤ 0), có ô sụp −0.124 vì khoá nhầm bản.
- **F70 (zl NO-GO).** Hiệu chỉnh không nhãn gần như miễn phí với descriptor mạnh (14/14 ô không thua) nhưng hỏng với NetVLAD. Hai kết quả này (F69, F70) chỉ là đọc sau sự kiện [H].

Khoảng trống cho A\*:

| # | Khoảng trống | Tình trạng |
|---|---|---|
| G1 | Một thành phần phương pháp mới, đăng ký trước, qua cổng trên tập chưa dùng | Chưa có (V9 và V10-A/B đều NO-GO) |
| G2 | Một luật "khi nào cấu trúc / fusion có ích", dự đoán trước được | F69 gợi ý cổng theo độ mạnh bằng chứng; addendum G đang kiểm |
| G3 | Phân tích theo frame: posterior, false-lock, recovery | Cần xuất `frames.npz` từ E53 |
| G4 | Lý thuyết: cận sai số theo độ tương quan lỗi giữa các kênh | Chưa viết |

**Nhận định chiến lược.** Đóng góp có thể đạt A\* là một **lý thuyết thực nghiệm về "bằng chứng vs suy luận"**: khi nào thêm cấu trúc, thêm kênh hay thêm kinh nghiệm thì có lợi, và dự đoán được điều đó trước khi chạy. Phần này có giá trị hơn việc cộng thêm +0.01 R@1. Vì vậy vòng 2 ưu tiên hai việc:
- các phép can thiệp có dự đoán viết trước (W1, V12-T);
- cổng theo độ mạnh bằng chứng (V12-G).

## 2. Ba mươi bốn ý tưởng vòng 2 (chọn lọc; ★ = chạy đêm nay)

**A. Luật "khi nào có lợi" (đóng góp lý thuyết)**
1. ★ **V12-G cổng theo độ mạnh bằng chứng.** Dùng fusion khi R@1 ảnh đơn trên fitting rows < 0.80. Thống kê này không có tham số fit nên không rò nhãn. Kiểm trên V10-C, V10-ms, V10-A2 (addendum G).
2. Cổng liên tục: trọng số kênh 2 = σ(a·(θ − e)), với e là độ mạnh bằng chứng. a và θ học trên một nhóm dataset, kiểm trên nhóm khác (leave-dataset-out).
3. Thay R@1 ảnh đơn bằng độ sắc của posterior (entropy trung bình trên fitting rows). Nếu cùng dự đoán thì đây là đại lượng nội tại của HMM.
4. Đường cong "gain theo độ mạnh bằng chứng" trên mọi ô V9 và V10. Hồi quy đơn điệu kèm khoảng tin cậy bootstrap. Đây là hình chính của bài.
5. Cận trên lý thuyết: với hai kênh có lỗi tương quan ρ, lợi ích kỳ vọng của OR / AND theo ρ và độ mạnh. Kiểm bằng W1 (bản sao: ρ = 1; ngẫu nhiên: không có tín hiệu).

**B. Điều kiện hoá bằng chứng không nhãn (V12-T)**

6. ★ ctr: trừ trung bình bản đồ.
7. ★ pw: PCA-whitening fit trên bản đồ.
8. ★ dba: database-side augmentation.
9. ★ rs: làm trơn theo tuyến.

Dự đoán đã viết: rs và dba double-count với prior thời gian của HMM.

10. Whitening fit trên các query chưa gán nhãn (transductive, online theo cửa sổ trượt). Vẫn hợp lệ vì không dùng nhãn.
11. Chuẩn hoá theo điều kiện (đêm / ngày): ctr riêng cho từng cluster điều kiện của query.
12. Kênh "đổi điều kiện": hiệu Q − ctr_query để mô hình hoá dịch chuyển miền.

**C. Fusion và đa kinh nghiệm**

13. ★ Đa tỉ lệ (megaloc518, salad518, megaloc224) OR / AND trên 11 dataset (D-ms).
14. ★ Descriptor mới BoQ (DINOv2) làm kênh thứ tư cho V10-C.
15. or2 có cổng (= 1, trên kinh nghiệm thay cho descriptor).
16. Sticky có ε học trên fitting rows (ε ∈ {0.01, 0.05, 0.2}, chọn bằng NLL fitting).
17. Chọn bản đồ theo query: K kinh nghiệm, nhưng mỗi query chỉ thấy bản có cùng điều kiện ánh sáng (gán không nhãn bằng thống kê ảnh).
18. Ghép AND có trọng số học (W2 CEI-residual co về 0). Chạy sau khi W1 cho biết AND nhạy với bản sao.

**D. Cơ chế (frames)**

19. Xuất `frames.npz` từ E53: posterior top-k từng frame, không đổi kết quả. Kiểm bit-identity trên một ô.
20. Phân rã lỗi: false-lock / lost / ambiguity. Đo thời gian phục hồi sau khoá sai.
21. Bản đồ xung đột (review hướng 08): những đoạn mà hai kinh nghiệm bất đồng. Hỏi xem or2 có sụp đúng ở các đoạn đó không (g3n casenet).
22. Support-rescue (hướng 13): frame nào HMM cứu được mà ảnh đơn sai, và vì sao.

**E. Dữ liệu mới và tổng quát hoá**

23. ★ Đa tỉ lệ cho msls-sf, 4s, qut, boreas (GPU agent).
24. Tập xác nhận thứ 9 ngoài NCLT / Boreas (Oxford RobotCar Seasons hoặc 4Seasons phần chưa dùng). Đăng ký trước theo luật pose-only như G4.
25. Kiểm cổng G trên G4 (nclt:g4): tập chưa từng dùng cho bất kỳ quyết định V10 / V12 nào.
26. Một bài kiểm "đổi bộ cảm biến": ảnh nhỏ 224 px như camera rẻ. megaloc224 đã có.

**F. Hiệu quả và tái lập**

27. Đo độ trễ của OR / AND và đa tỉ lệ (ms / frame) để đặt cạnh gain. Bảng Pareto.
28. Gói tái lập: một lệnh chạy lại toàn bộ bảng V10 / V12 từ dataset public. Kaggle notebook public.
29. Kiểm tra "tham số ổn định": E53 fit trên fold 0 so với fold 1, độ lệch β và τ.

**G. Viết bài**

30. Hình 1: gain theo độ mạnh bằng chứng (ý 4), gộp mọi pilot.
31. Bảng âm tính có kiểm soát: các nhánh NO-GO (V9, V10). Đây là bằng chứng "evidence, not inference".
32. Mục lý thuyết (ý 5) cùng dự đoán W1 và kết quả.
33. Kế hoạch T-RO: G1 qua cổng trên tập 9 thì nộp; nếu không, RA-L kèm thông điệp luật khi nào có lợi.
34. Phụ lục giao thức: mọi addendum và thời điểm khoá (A–G) để reviewer kiểm.

## 3. Thực thi đêm nay (đến 23:50 UTC)

| Đợt | Nội dung | Trạng thái |
|---|---|---|
| V10-A / B | or2, zl | Đã chấm: NO-GO (F69, F70) |
| V10-C, C2, A2, ms1–5 | Fusion descriptor, sticky / K = 3, đa tỉ lệ | Đang chạy. Chấm khi xong, kèm cổng G |
| W1 (v11w1) | Bản sao / ngẫu nhiên | Đang chạy (264 job) |
| V12-T | ctr / pw / dba / rs × 16 ds × 3 desc | Đang chạy (396 job) |
| GPU | ms msls-sf / 4s / qut, BoQ, ms boreas | Agent GPU. 5 tài khoản dành riêng cho trích (`l4_exclude.txt`) |
| V12-G | Chấm từ output có sẵn, không cần job mới | Chấm khi các đợt trên xong |
| Kế tiếp nếu còn giờ | ý 14 (BoQ vào V10-C), ý 25 (cổng G trên G4) | Theo thứ tự |

Chiến lược tài nguyên không đổi so với V11:
- `plan.py --eps 0 --l4`; ô nặng (≈ 70 GB RAM) chỉ chạy trên VM L4.
- GPU theo thứ tự RTX → L4 → T4, mỗi bậc 10 phút × 3 lần.
- Quota GPU tuần đã cạn trên nhiều tài khoản và reset 00:00 UTC, sau giờ dừng. Vì vậy các ô L4 còn lại xếp hàng trên các tài khoản còn quota.
