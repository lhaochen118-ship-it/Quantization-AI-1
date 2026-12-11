# 05 — Suy luận và diễn giải của Claude (phiên "HMM-Core Localization", 27–29/11/2026)

File này là **diễn giải**, không phải bằng chứng.

- Mỗi suy luận có nhãn [H] (giả thuyết) hoặc [S] (được hỗ trợ), kèm F-ID hay run làm căn cứ.
- Khung chat sau nên coi đây là bản đồ ý tưởng để lên kế hoạch, và **kiểm lại** trước khi đưa vào paper.

## 1. Lợi ích của HMM đến từ đâu: cơ chế

1. **Tích hợp bằng chứng theo thời gian trên một tuyến có thứ tự** [S, F23].
   - Mỗi frame cho một likelihood mờ trên bản đồ. Transition dịch khối niềm tin theo hướng đi, nên đỉnh đúng được cộng dồn, còn các đỉnh sai (aliasing) không xếp hàng theo thời gian nên bị triệt tiêu.
   - Xáo frame thì lợi ích mất, nên đây đúng là tích hợp theo thời gian chứ không phải điều gì khác.
2. **Hiệu chỉnh mức tin cậy quan trọng ngang độ chính xác** [S, F02, F13].
   - Bằng chứng liên tiếp phụ thuộc mạnh: β* = 0.1–0.35 tương ứng ρ khoảng 0.5–0.8 theo mô hình AR(1).
   - HMM ngây thơ (β=1) tự tin quá nhanh, khoá sai rồi không thoát ra được.
   - Hầu hết lợi ích ở dữ liệu tốc độ frame cao chỉ xuất hiện sau khi temper đúng.
   - Đây là lý do một HMM "đúng sách" có thể thua SeqSLAM nếu không temper.
3. **Bằng chứng ngoài ngoại hình được lan truyền** [S, F22].
   - Hình học chỉ có ở 1/3 số frame CMU, nhưng HMM đẩy nó sang các frame lân cận (0.820 → 0.933).
   - Một cơ chế re-rank từng ảnh không làm được việc này (0.773).
   - Đây là luận điểm mạnh nhất cho thiết kế "HMM là lõi": mọi nguồn bằng chứng vào cùng một posterior và được chia sẻ theo thời gian.
4. **Ứng viên tốt hơn cho 6DoF** [S, F19, F21].
   - HMM chọn đúng vùng, còn PnP lo độ chính xác mét.
   - Lợi ích lớn khi retrieval yếu (office_loop +0.19 ở 0.5 m), gần 0 khi retrieval đã mạnh (RobotCar SALAD).

## 2. Bản đồ chế độ: khi nào lợi nhiều, ít, hoặc không lợi [S, tổng hợp 02/03]

| Chế độ | Ví dụ | Lợi ích so với ảnh đơn | So với SeqSLAM | Vì sao [H] |
|---|---|---|---|---|
| Đồng bộ khung hình, ~1 node/frame, descriptor yếu | Nordland NetVLAD, QUT-SB, St Lucia NetVLAD | **rất lớn** (+0.4 đến +0.6) | thắng, nhưng SeqSLAM cũng mạnh | prior chuyển động gần như oracle (A02, F04) |
| Chuỗi dài, vận tốc thật thay đổi hoặc có dừng | 4Seasons, Oxford, Brisbane, NCLT | **lớn** (+0.05 đến +0.35) | thắng rõ | SeqSLAM giả định vận tốc không đổi; HMM có kernel rộng, LV hoặc ME |
| Vận tốc đều, descriptor mạnh | CMU / RobotCar với SALAD, MegaLoc | nhỏ (+0.01 đến +0.02) | hoà | ảnh đơn đã gần trần; sequence RobotCar ngắn (khoảng 8 frame, cold start) |
| Đồ thị không gian cấp thành phố, sequence ngắn | MSLS | nhỏ đến 0 | hoà hoặc thua nhẹ | transition trên đồ thị 2D kém thông tin; sequence ngắn; LV hỏng |
| Revisit ngắn xen đoạn đường mới | KITTI | **0 hoặc âm** | thua | phần lớn thời gian ở off-map; bắt lại chậm; thay đổi ngoại hình nhỏ nên ảnh đơn đã tốt |

Hệ quả cho paper:

- Claim chính nên đặt ở **hàng 2** (dữ liệu thật, vận tốc thay đổi) và ở **chất lượng mức tin cậy** (NLL, CW).
- Hàng 1 phải được gắn nhãn "chế độ thuận lợi".
- Hàng 4–5 là giới hạn trung thực, đồng thời là cơ hội cải tiến (mục 6).

## 3. Vì sao vận tốc ẩn (LV) lúc giúp, lúc hại [S, F07, F16, E18c]

- Ở khoảng 1 node/frame, độ dịch trên bản đồ bị lượng tử hoá và nhiễu. Nó không phải một "chế độ vận tốc" kéo dài.
- Một kernel rộng không nhớ (fixed) là transition tốt hơn. Tăng độ dính của vận tốc (0 → 0.95) làm NLL calibration xấu đều.
- LV có lợi khi vận tốc thật sự đổi chế độ và kéo dài: dừng / đi, time-warp, query thưa khoảng 6 node/frame.
- **IMM+ME** (trộn về phân phối vận tốc calibration, lồng được kernel cố định khi stay=0) là dạng trung gian. Nó giữ lợi ích của LV ở oxford, nord-tw, brisbane và gần như không mất ở các nơi khác (E18c).
- [H] Đưa IMM+ME vào bộ chọn E18 có thể vừa sửa N2 vừa giảm nhu cầu fallback.
- Trên MSLS, LV hỏng vì "vận tốc" theo arc-length trên đồ thị không gian không có nghĩa nhất quán.

## 4. Chọn mô hình bằng NLL calibration: điểm mạnh và lỗ hổng [S, N8, F18]

- **Điểm mạnh:**
    - không dùng thông tin test;
    - tự chuyển sang fixed kernel ở vận tốc đều, sang LV/ME/IA ở vận tốc thay đổi (F08);
    - fallback suy biến bảo đảm "gần như không thua ảnh đơn".
- **Lỗ hổng:**
    - NLL (cả phân phối) và R@1 (top-1) không đồng thuận. Ở rc CosPlace/MixVPR, bộ chọn chọn ảnh đơn và mất 0.015–0.034 R@1.
    - Khi calibration chỉ có 1 traversal mà traversal test có điều kiện khác (đêm ở 4s3), bộ chọn chọn sai mô hình.
- **Cách sửa [H]:**
    - chọn theo cross-fitting trên nhiều sequence calibration, có phạt phương sai;
    - hoặc trung bình mô hình Bayes (BMA) theo posterior của các mô hình, là một HMM mixture tự nhiên thay vì chọn cứng một mô hình;
    - BMA nhất quán với tinh thần "HMM là lõi" và loại bỏ cliff do chọn sai.

## 5. Những điều Claude tin là đúng nhưng CHƯA kiểm [H]

1. **H2 (chữ U ngược)** gần như chắc đúng nhìn vào 126 ô: lợi ích lớn nhất ở single R@1 khoảng 0.3–0.7, gần 0 khi ≥ 0.95. Kiểm bằng hồi quy bậc hai, chi phí vài phút CPU.
2. **β* liên hệ được với ρ̂ đo trực tiếp** từ chuỗi LLR của calibration (H5, H6b). Nếu đúng, có thể bỏ lưới β, và đây là bằng chứng mạnh cho lý thuyết T1.
3. **Lock-in không phải lỗi chính:** T4.1 cho CMU NetVLAD lock-in 401/2550, còn outage 1104 và near-miss 910.
   - Lỗi chủ yếu là "frame đúng không có trong top-10 ảnh đơn", tức emission quá yếu, và lệch vài mét.
   - Hướng cải thiện nên nhắm vào emission (hình học, descriptor tốt hơn) và **độ phân giải vị trí** (near-miss), không phải transition.
4. **Cold start chiếm phần lớn lỗi RobotCar** (155/268): sequence ngắn. Mọi so sánh trên RobotCar bị trần bởi độ dài sequence.
5. **KITTI có thể cứu** nếu dùng map từ một traversal riêng và bật null có tune exit rộng hơn. Nhưng có thể đó chỉ là chế độ không cần sequence (ảnh đơn 0.84 với thay đổi nhỏ). Không nên dồn công.

## 6. Ý tưởng cải tiến (xếp theo tỉ lệ kỳ vọng / chi phí, theo đánh giá của Claude)

1. **Bộ chọn mạnh hơn** (cross-fit hoặc BMA, mục 4) + **IMM+ME vào ứng viên** (mục 3). Chỉ CPU, dữ liệu sẵn có. Kỳ vọng sửa N2 và N8, tăng số ô thắng SeqSLAM.
2. **Hình học vào HMM trên nhiều dataset hơn** (4Seasons, Oxford, MSLS). Đây là luận điểm "lan truyền" mạnh nhất (P8). Cần GPU (k09 trên L4x4, runner đã có).
3. **Off-map / null đúng nghĩa:** tune exit với lưới rộng hơn (R11), đánh giá trên NCLT (27 % query off-map) và Oxford, không chỉ KITTI.
4. **H2 / H5 / H6b** chỉ là phân tích, gần như miễn phí, và củng cố phần lý thuyết.
5. **Độ phân giải vị trí trong HMM** (nội suy, hay node con giữa các reference) để giảm near-miss. CPU.
6. Baseline CaseVPR và đánh giá trên server chính thức (RobotCar / CMU Seasons) nếu nhắm venue robotics.

## 7. Câu chuyện paper mà Claude thấy vững nhất (đề xuất, chưa được người dùng duyệt)
> "Một HMM được hiệu chỉnh đúng, gồm emission LLR hoặc tempered, trọng số phụ thuộc bằng chứng, trạng thái vận tốc quan sát qua thay đổi ngoại hình và hình học như emission, là một khung suy luận chung. Nó:
> (i) không thua ảnh đơn nhờ fallback suy biến có nguyên tắc;
> (ii) thắng SeqSLAM và các sequence descriptor đã học, cả online lẫn offline với cùng look-ahead;
> (iii) cho niềm tin đã hiệu chỉnh và phát hiện off-map;
> (iv) lan truyền bằng chứng thưa (hình học) dọc chuỗi;
> (v) nâng 6DoF dưới cùng ngân sách matching."

Đi kèm phải có:

- bản đồ chế độ (mục 2), trong đó MSLS và KITTI là giới hạn được nói rõ;
- lý thuyết T1 (β_t từ AR(1)) với dose-response F13.

Các điểm reviewer sẽ tấn công:

- (a) Nordland là chế độ oracle-like;
- (b) calibration cùng tuyến;
- (c) thay đổi A32 có tham chiếu test;
- (d) DINOv2 naive;
- (e) baseline học sâu out-of-domain.

Tất cả đã ghi ở 03 §B. Cần thêm Holm theo họ giả thuyết, và thống kê theo dataset thay vì theo ô.

## 8. Lỗi của chính Claude trong phiên, và bài học về cách làm (chi tiết: `reports/ENGINEERING_LESSONS.md` R1–R17)
Lỗi về phương pháp:

- **A21–A26:** baseline bị thiệt (lưới hẹp), sai đơn vị, LLR sai trọng số. Bài học: mọi baseline phải được hưởng lưới data-driven như phương pháp đề xuất.
- **A33:** dùng chung 322 px cho mọi model. Bài học: mỗi model phải dùng input chính thức của repo gốc, và có self-check.
- **A34:** so baseline causal với số công bố offline. Bài học: luôn tách online và offline.
- **I30 / R11:** tham số chọn ở biên lưới. Bài học: gắn cờ khi ở biên, mở rộng lưới một lần.

Lỗi vận hành:

- container khởi động lại giết job (R4);
- script hơn 1 MB bị từ chối (R5);
- upload bằng symlink ra zip rỗng (R6);
- hai job Boreas trong một phiên gây OOM (R15);
- batch không giảm khi tăng độ phân giải (R16);
- `pgrep` tự khớp chính nó (R17).
