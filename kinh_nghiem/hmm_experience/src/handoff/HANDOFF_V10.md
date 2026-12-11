# Bàn giao v10 — HMM-Core Localization (06/12/2026)

**Một file thay bộ PDF1–4 (Ops Plan §7.2).** Thay cho bàn giao v9 (lưu ở `handoff/archive_2026-12-06/HANDOFF_V9.md`).

| Phần | Thay cho | Nội dung |
|---|---|---|
| Phần 0 | — | **MỚI trong v10: toàn bộ đợt V10–V13 (04–06/12), đọc trước** |
| Phần 1 | PDF1 | Khoa học (giữ từ v9, cập nhật ở §1.1 mục 8 và §1.5) |
| Phần 2 | PDF2 | Kỹ thuật và vận hành (giữ từ v9 + bài học A94–A99 ở §0.6) |
| Phần 3 | PDF3 | Trạng thái và resume (cập nhật v10 ở §0.8) |
| Phần 4 | PDF4 | Đánh giá A\* và hướng mới (giữ v9 + §0.9 cập nhật) |

- Nhánh duy nhất: `hmm-core-localization`. Phương pháp cuối **không đổi: H35v4** (D45).
- **Nguồn số liệu:** mọi số trong Phần 0 lấy từ các file kết quả JSON (`research/pilots/out_v10/`, `out_v12/`,
  `out_v13/`, `out_r3/`) và báo cáo sinh tự động `research/reports/V10_*.md`, `V11_W1.md`, `V12_*.md`, `V13_TRACE.md`,
  `R3_SYNTH.md`; F-ID trong `research/FINDINGS.md` (F01–F81), quyết định `research/DECISIONS.md` (D01–D50), lỗi vận hành
  `research/ISSUES.md` (A01–A99), giao thức `research/PROTOCOL.md` (v1–v8, addendum A–K).
- Mức bằng chứng: [V] tập xác nhận khoá trước; [S] ô dev; [P] pilot chỉ dùng calibration; [P-synthetic] mô phỏng có
  oracle chính xác; [H] giả thuyết / đọc sau (post hoc); [L] tài liệu.
- Luật quyết định chung (khoá trước mọi lần chạy, mọi addendum C–K): **GO nếu Δ > 0 trên ≥ ⌈2n/3⌉ ô và không ô nào
  < −0,005**; n = số ô có đủ mọi fold (ô thiếu fold không bao giờ được chấm một phần).

---

# Phần 0 — MỚI trong v10 (đọc trước)

## 0.1 Một trang

1. **Không thành phần mới nào vào phương pháp.** Mọi nhánh "thêm bằng chứng / sửa bằng chứng" của V10–V13 đều NO-GO trên
   dữ liệu thật theo luật khoá trước, trừ ba kết quả nhỏ: or3 (3 bản đồ, mỏng), cổng bằng chứng trên AND đa tỉ lệ (sát
   ngưỡng), và dose-response P2.
2. **Câu chuyện khoa học mạnh lên ở phía "cơ chế":** mô phỏng có oracle chính xác (R3, F71/F71b) cho thấy khi nhiễu
   bền theo thời gian và theo trạng thái thì HMM hiệu chỉnh (công thức E53) không gỡ được, còn cập nhật cạnh chính xác
   gỡ được 99,8–100 % khoảng trống. Trên dữ liệu thật, làm yếu bằng chứng làm tăng lợi ích của cấu trúc (P2 GO), bản
   sao kênh không bị đếm đôi và kênh ngẫu nhiên không pha loãng (W1, 4/4 dự đoán đúng).
3. **Nhưng chuyển giao sang dữ liệu thật thất bại:** innovation mức nút (V12-inn) NO-GO; ước lượng TRACE cạnh chính
   xác trên dữ liệu thật (V13) NO-GO rất rõ — mô hình nhiễu AR(1) theo trạng thái không mô tả được động học similarity
   thật (xem §0.3, F80).
4. **Kết luận chiến lược (ý kiến Claude, [H]):** giới hạn còn lại là *mô hình hoá* sự phụ thuộc của bằng chứng thật
   (đỉnh similarity trôi qua nhiều nút lân cận, không phải nhiễu AR(1) cố định trên một nút), không phải luật cập nhật.
   Bài A\* cần một mô hình nhiễu học được (TRACE-E1/E2) hoặc phải đóng khung là "giải thích cơ chế + giới hạn", không
   phải "phương pháp mới".

## 0.2 Mọi thí nghiệm đã chạy trong V10–V13 (luật khoá: PROTOCOL v8 addendum C–K)

Cột "Ô": số ô đủ fold được chấm / số ô dự kiến; phần thiếu và lý do ở §0.5.

| Mã | Thí nghiệm (một dòng) | Addendum | Kết quả | Số chính | Ô | F-ID | Báo cáo |
|---|---|---|---|---|---|---|---|
| V10-A `or2` | HMM đa trải nghiệm: bản đồ A + bản đồ B căn hàng xen kẽ (soft-OR), E53 không đổi | C | **NO-GO** | Δ>0 8/22 (cần 15), mean −0,0035, worst −0,1236 (boreas:g3n casenet) | 22/22 | F69 | `V10_MEXP.md` |
| V10-B `zl` | Hiệu chỉnh 0 nhãn query: fit E53 trên traversal B của bản đồ dùng làm query | C | **NO-GO** (không thua) | không thua 16/22 (cần 15) nhưng mean −0,0073 < −0,005 | 22/22 | F70 | `V10_MEXP.md` |
| V10-A2 `or2s` | or2 + kernel "dính" (ε = 0,05 chuyển giữa trải nghiệm) | D | **NO-GO** | 6/22 (cần 15), worst −0,157, mean −0,0065 | 22/22 | F73, F81 | `out_v10/mexp2/summary.json` |
| V10-A3 `or3` | 3 bản đồ (A + 2 B tốt nhất) xen kẽ, so với s3 (A đơn, cùng query) | D | **GO, mỏng** | 8/11 (cần 8), worst −0,0049, mean +0,0019; \|Δ\| ≤ 0,0015 trên 7/11 ô | 11/11 | F73, F79, F81 | idem |
| V10-A3 `or3s` | or3 + kernel dính | D | **NO-GO** | 6/11 (cần 8), worst −0,0298 (oxford netvlad) | 11/11 | F81 | idem |
| V10-C fusion | Hai descriptor (cặp yếu, mạnh cố định trước): AND (nối đặc trưng) / OR (xen bản đồ) | D, D-ext | **NO-GO** | OR 22/55, AND 31/55 (cần 37); 16 dataset gốc: OR 16/40, AND 24/40 (cần 27) | 55 | F72, F81 | `V10_FUSE.md` |
| V10-C ms | Fusion đa tỉ lệ (megaloc 518/224, salad 518) | D-ms | **NO-GO** | OR 28/58, AND 37/63 (cần 39/42) | 58/63 | F72 | idem |
| V10-C BoQ | Fusion với BoQ | D-boq | **NO-GO** | OR 3/20, AND 7/23 | 20/23 | F72 | idem |
| V11-W1 | Can thiệp có kiểm soát: kênh nhân đôi (dup) và kênh ngẫu nhiên (rand), AND / OR, salad & netvlad | E | **4/4 dự đoán đúng** | dup AND 25/28, OR 21/24 trong ±0,002; rand AND 19/26, OR 20/24 ≤ +0,002; không pha loãng OR (mean +0,008); AND+rand có thể sập ô (worst −0,240) | 28 | F78 | `V11_W1.md` |
| V12-T | Điều kiện hoá không nhãn trên bản đồ: ctr (trừ tâm), pw (PCA-whitening), dba (database augmentation), rs (làm mịn theo tuyến) | F | **NO-GO cả 4** | ctr 21/43, pw 15/42, dba 17/43, rs 15/37; rs/dba hại nhất (worst −0,135 / −0,061) | ≤ 43/48 | F75 | `V12_TF.md` |
| V12-G | Cổng bằng chứng (θ = 0,80 trên R@1 ảnh đơn của fold khác) đặt lên fusion | G | **AND đa tỉ lệ GO (9/13, sát ngưỡng); còn lại NO-GO / không kiểm được** | ms-AND 9/13 cần 9, worst −0,0004; ms-OR 8/13 NO-GO; v10c-AND 14/19 nhưng ô −0,0072 → NO-GO; v10c-OR 8/19; BoQ: chỉ 2 ô cổng bật → không kiểm được; or2s 5/8 NO-GO | — | F74, F81 | `V12_GATE.md` |
| V12-N | Dose-response: thêm nhiễu Gauss σ ∈ {0,5; 1; 2} vào descriptor, đo lợi ích cấu trúc G = H35v4 − ảnh đơn | H | **P2 GO, P1 NO-GO, P3 không ủng hộ** | P2 (G(σ=1) > G(0)) 29/40 cần 27; P1 (G(0,5) > G(0)) 21/40; P3 chữ U ngược 2/39 | 40/48 | F76, F81 | `V12_NZ.md` |
| V12-inn | Innovation mức nút trên dữ liệu thật: Q'_t = Q_t − â·Q_{t−1} | J | **NO-GO mọi descriptor** | gộp 13/32 (cần 22), worst −0,123, mean −0,013 | 32/48 | F77, F81 | `V12_INN.md` |
| R3-W1 | Benchmark tổng hợp có oracle chính xác (100 cấu hình δ × a × K × kiểu) | I | **P-I1..P-I4 GO** (P-I2 capture NO-GO như dự đoán) | xem F71 | 100/100 | F71 | `R3_SYNTH.md` |
| R3-I2 | Cập nhật cạnh chính xác với (â, δ̂) fit trên seed calibration | I2 | **P-I5 GO 10/10** | thu 99,8–100 % khoảng trống tempered → oracle | 10/10 | F71b | idem |
| **V13 TRACE** | Cập nhật cạnh chính xác (TRACE-edge) trên dữ liệu thật, harness tối giản riêng | K | **NO-GO cả P-K1 và P-K2** | P-K1 edge > node 7/44 (cần 30), mean −0,118, worst −0,822; P-K2 edge > inn 22/44, mean −0,031; inn > node 3/44 | 44/47 | F80 | `V13_TRACE.md` |

## 0.3 Findings mới

### 0.3.1 Tích cực (đều [P] trừ khi ghi khác)

| # | Khẳng định | Số | F-ID |
|---|---|---|---|
| P1 | Cơ chế (mô phỏng): HMM nhiệt độ hiệu chỉnh không gỡ được nhiễu bền theo thời gian và theo trạng thái; cập nhật cạnh chính xác gỡ được, kể cả khi tham số fit từ calibration | δ 1, a 0,9: R@1 tempered 0,437 → oracle 0,896 = edge_hat 0,896; P-I5 10/10 | F71, F71b [P-synthetic] |
| P2 | Lợi ích cấu trúc tăng khi bằng chứng yếu đi (dữ liệu thật) | G(σ=1) > G(0) trên 29/40 ô | F76 |
| P3 | HMM hiệu chỉnh không đếm đôi kênh trùng | AND 25/28, OR 21/24 trong ±0,002 | F78 |
| P4 | OR không bị pha loãng bởi kênh vô nghĩa | OR + rand mean +0,008 | F78 |
| P5 | Phần lớn thiệt hại của fusion bị cổng bằng chứng chặn | ms: worst sau cổng ≥ −0,003 | F74 |
| P6 | 3 bản đồ (or3) không hại và hơi lợi | 8/11, mean +0,0019 | F81 |
| P7 | Hiệu chỉnh 0 nhãn query gần như miễn phí với descriptor mạnh | salad/megaloc/casenet ngoài nhóm đêm: không thua 14/14 [H, post hoc] | F70 |
| P8 | Một bản đồ thứ hai giúp khi bằng chứng là nút thắt | ô ảnh đơn < 0,80: or2 dương 5/7 [H, post hoc] | F69 |

### 0.3.2 Âm / bác bỏ / trung tính (báo như đã chạy)

| # | Kết quả | F-ID |
|---|---|---|
| N1 | Thêm descriptor thứ hai (AND / OR, đa tỉ lệ, BoQ) không cho lợi ổn định so với H35v4 đơn | F72, F81 |
| N2 | Đa trải nghiệm 2 bản đồ (or2, or2s) NO-GO; kernel dính làm tệ thêm (or3s < or3) | F69, F73, F81 |
| N3 | Hiệu chỉnh 0 nhãn NO-GO (mean −0,0073), hỏng ở descriptor yếu | F70 |
| N4 | Điều kiện hoá không nhãn (ctr, pw, dba, rs) đều NO-GO; rs, dba đếm đôi bằng chứng đúng như dự đoán | F75 |
| N5 | Innovation mức nút (chuyển giao F71) NO-GO; dự đoán "netvlad GO" trượt (6/10) | F77 |
| N6 | TRACE cạnh chính xác trên dữ liệu thật NO-GO, thua cả HMM nút thường (mean −0,116, worst −0,82) | F80 |
| N7 | P1 (σ = 0,5) NO-GO; P3 (chữ U ngược theo σ) không thấy trên dữ liệu thật (2/39) | F76 |
| N8 | Cổng bằng chứng không cứu được v10c (ô −0,0072) và or2s; BoQ không kiểm được | F74 |
| N9 | AND với kênh ngẫu nhiên có thể sập một ô (−0,240) | F78 |

### 0.3.3 V13 TRACE (F80) chi tiết

- Harness riêng tối giản (không phải E53): similarity chuẩn hoá theo hàng z_t, một kernel chuỗi fit trên dòng fit của fold,
  leak 1e-3, reset mỗi chuỗi; 3 arm dùng chung kernel và lưới β {0,05…2}, β chọn theo NLL lọc trên dòng fit; (δ̂, â)
  gộp trên toàn bộ dòng fit của fold. G0: edge khớp `r3_synth.forward_edge` 1e-8 (và 1,7e-13 sau sửa miền log), mutation
  bị bắt; chạy thử 2 ô Kaggle trước cả đợt.
- **Trung bình R@1 theo descriptor (44 ô):**

  | descriptor | ô | ảnh đơn | node (HMM nhiệt độ) | inn (innovation nút) | edge (TRACE) |
  |---|---|---|---|---|---|
  | netvlad | 15 | 0,586 | **0,717** | 0,649 | 0,631 |
  | salad | 15 | 0,895 | **0,924** | 0,794 | 0,756 |
  | megaloc | 14 | 0,898 | **0,923** | 0,862 | 0,826 |

- **P-K1 NO-GO** (edge > node 7/44; theo descriptor 2/15, 2/15, 3/14), **P-K2 NO-GO** (edge > inn 22/44). Edge chỉ thắng
  ở dữ liệu đồng bộ Nordland (nord salad +0,082, netvlad +0,077, megaloc +0,026; nord-tw +0,007…+0,013; qut-sb salad
  +0,005) — đúng chế độ mà giả định "một nút đúng, tốc độ đều" gần đúng.
- â fit trên dữ liệu thật 0,77–0,82 (nhiễu rất bền), δ̂ 3,8–4,3 (z-score): với β = 1, hệ số "ở lại" exp(â·δ̂²/s²) ≈ e³⁵ → bộ
  lọc gần như đóng băng; β nhỏ làm yếu cả phần node. Đọc [H]: tập dương thật trải qua nhiều nút lân cận và đỉnh
  similarity trôi theo chuyển động, nên nhiễu "bền theo nút" của mô hình AR(1) không có thật: â đo chủ yếu sự trơn không
  gian–thời gian của similarity, không phải nhiễu cố định. Luật cập nhật đúng (F71b) cần một mô hình nhiễu đúng.
- Thiếu 3 ô: 4s megaloc (không có descriptor) và 1 ô fold lẻ (xem `V13_TRACE.md`).

## 0.4 Quyết định mới (D45–D50)

| # | Quyết định |
|---|---|
| D45 | V10-A or2, V10-B zl, V10-C fusion, V12-T, V12-inn đóng (NO-GO); H35v4 đơn là phương pháp cuối |
| D46 | Đóng khung đóng góp: "bằng chứng vs suy luận" (R3 F71/F71b, P2 F76, W1 F78, cổng F74) |
| D47 | Kiểm metadata GPU của từng họ kernel trước một đợt (A96) |
| D48 | (người dùng) acc29, acc16: chỉ T4×2 (`T4_ONLY`) |
| D49 | V13 TRACE NO-GO: không đưa cập nhật cạnh chính xác vào phương pháp; mô hình nhiễu AR(1) theo nút bị bác trên dữ liệu thật |
| D50 | or3 GO nhưng mỏng (\|Δ\| ≤ 0,0015 trên 7/11 ô): ghi nhận, không đưa vào phương pháp; cổng ms-AND GO sát ngưỡng: ghi nhận, chỉ claim ở mức "cổng chặn thiệt hại" |

## 0.5 Ô không chạy được (và vì sao) — không ô nào bị bỏ vì kết quả

| Nhóm | Ô / job | Lý do | Ảnh hưởng |
|---|---|---|---|
| Thiếu descriptor CaseNet | V10-C cặp megaloc+casenet trên oxford, oxford:alt, msls-cph, msls-sf, nordseg5, nord-timewarp (39 job) | CaseNet chưa từng được trích cho các dataset này | Chỉ cặp megaloc+casenet; kết luận NO-GO của V10-C không đổi |
| Thiếu descriptor MegaLoc cho 4Seasons office_loop (`4s`) | V10-C, V12-T/N/inn, V13 trên `4s` megaloc (~40 job) | Dump `hmm-k02-4s-stopgo` không có megaloc | ô 4s megaloc thiếu; 4s netvlad/salad đủ |
| `nord-timewarp` | 10 job V10-C | Tên dataset viết sai trong danh sách mở rộng D-ext (trùng `nord-tw` đã có) | Không có ô mới; nord-tw được chạy |
| `rs` trên MSLS | 4 job V12-T | MSLS là đồ thị không gian, không có toạ độ tuyến `s` → phép làm mịn theo tuyến không xác định | rs chấm trên các dataset có `s` |
| V12-N: nz trên một số ô | 8/48 ô P1/P2 | nz trên qut-gp / qut-sb / kitti / 4s megaloc ... (một phần do thiếu megaloc 4s; xem `V12_NZ.md` danh sách thiếu) | Kết luận P2 GO, P1 NO-GO trên 40 ô |
| V12-inn / V12-T | ô thiếu ở 4s megaloc và các ô còn thiếu liệt kê trong `V12_INN.md`, `V12_TF.md` | như trên | NO-GO trên mọi phần đã chấm |

Đã sửa trong v10 để không còn ô nào "thiếu vì lỗi của ta": A98 (12 h), A99 (nord-tw / cmu-q3 / msls-or), A99b (tràn số
TRACE), hết quota GPU (chuyển sang CPU).

## 0.6 Bài học vận hành mới (bắt buộc đọc; chi tiết `research/ISSUES.md`)

1. **A95 — lọc đường dẫn ảnh sai:** bộ lọc "/stereo_centre" khớp cả `segmentation_masks_small/stereo_centre` → dump
   oxford đa tỉ lệ / BoQ sai (cosine 0,04). Luôn kiểm cosine theo hàng với dump gốc trước khi đăng ký dataset mới.
2. **A96 — kernel "RTX" chạy trên T4×2 do code của ta:** `stage()` NỐI competition RTX vào competition L4 có sẵn → kernel
   mang 2 competition → Kaggle cấp T4×2. Ban đầu Claude báo sai là "Kaggle tự cấp"; sai, đã sửa và ghi bài học: luôn
   `kernels pull -m` kernel đầu tiên của mỗi builder, so `machine_shape` + `competition_sources` với tầng mục tiêu, so
   tầng yêu cầu với `gpu_names` trong ledger; **loại trừ code của mình trước khi đổ cho Kaggle**. acc29, acc16 chỉ
   có T4×2 (D48).
3. **A97 — đầy đĩa (46 GB staging đa tỉ lệ) giết 10/13 orchestrator và làm hỏng 132 JSON:** xoá staging ngay sau khi
   publish; `import.sh` có bước sửa JSON (`repair.py`).
4. **A98 — job vượt trần 12 h của Kaggle:** mô hình chi phí ước 150 phút, thực tế 560–720+ phút cho boreas:all 3 bản đồ.
   Sửa: `run_e53` ghi JSON kết quả ngay sau "test refits" (checkpoint), mexp2 bỏ các phần phụ (conformal / T2 / lag) mà
   scorer không dùng (R@1, n giống hệt; kiểm trên oxford netvlad s3 f0: R@1 / n bằng nhau tuyệt đối 7/7 khoá, NLL lệch
   1e-8 do máy khác). **Chưa làm:** hiệu chỉnh lại mô hình chi phí cho mexp2 boreas:all.
5. **A99 — 3 lỗi code làm job chết (không làm sai số đã báo):**
   (a) `v8_diag.make_folds` gọi `bench.load` → dataset `-tw` / `-q<k>` (nord-tw, cmu-q3) không tải được; sửa: đi qua
   `bench.episodes` (dataset khác không đổi). (b) mảng theo hàng `meta["speed"]` của episode time-warp không được cắt
   khi lấy dòng calibration / fold (`calib_only`, `fold_eps`); sửa: `data.rows_meta`. (c) `v10_mexp.interleave` gọi
   `np.diff(None)` với MSLS (s = None) trước khi kiểm None; sửa thứ tự điều kiện. Mỗi bản sửa kiểm trên 2 ô Kaggle
   trước khi chạy cả đợt.
6. **A99b — tràn số trong V13 TRACE:** `exp(a·δ²/s²)` tràn với δ̂ lớn (z-score) → 22/99 ô chết. Sửa: tính hệ số "ở lại"
   trong miền log (chính xác, khớp `forward_edge` 1,7e-13 ở g = 682). Ô đã chạy trước không đổi (cùng toán học).
7. **Container khởi động lại 3 lần trong 24 h (14:30, ~03:00, ~04:30 UTC):** mọi orchestrator / script tổng kết chết, phiên
   Kaggle vẫn chạy. Luôn chạy lại orchestrator từ `wt_<wave>` (resume từ state) và script tổng kết; đặt lịch kiểm tra
   định kỳ (send_later) thay vì chỉ dựa vào tiến trình nền. Lệnh chờ nền có trần 2 h.
8. **Quota GPU tuần (30 h / tài khoản) hết giữa đợt:** orchestrator lặp lại push thất bại vào cùng tài khoản. Khi thấy
   "Maximum weekly GPU quota", chuyển job còn "planned" sang phiên CPU (`plan.py --eps 0` không `--l4`).
9. **Kiểm trước khi chạy cả đợt (người dùng nhấn mạnh):** mỗi code mới → test cục bộ (G0, test cơ chế, mutation) → 1–2 ô
   trên Kaggle → mới chạy cả đợt. Lần này đã bắt được 4 lỗi trước khi tốn cả đợt (v13 chia 0, nord-tw speed, ...).
10. **Audit độc lập 2 agent (06/12):** đối chiếu 1 158 file fusion + 1 789 file arm/ref: cùng n, cùng fold hash, không rò
    test vào fit, pooling theo n và chỉ ô đủ fold, comparator đúng addendum, quarantine ngoài glob. Không lỗi nào làm
    sai chỉ số / kết luận. Ghi chú nhỏ: V10-C chưa in kết luận riêng cho 16 dataset gốc (nay có: OR 16/40, AND 24/40,
    NO-GO); VERSION của v10_fuse không đổi khi trích lại oxford (chỉ git phân biệt).

## 0.7 Code và dữ liệu mới

| Loại | Vị trí |
|---|---|
| Pilot V10 | `research/pilots/v10_fuse.py` (V10-C, `run_e53` có checkpoint A98), `v10_mexp.py` (or2, zl), `v10_mexp2.py` (or2s, s3, or3, or3s) |
| Pilot V11 | `research/pilots/v11_w1.py` (scorer W1; arm dup / rand nằm trong v10_fuse) |
| Pilot V12 | `research/pilots/v12_tf.py` (ctr / pw / dba / rs, nz05 / nz1 / nz2, inn; `summary`, `summary_nz`, `summary_inn`), `v12_gate.py` |
| R3 / V13 | `research/pilots/r3_synth.py` (oracle chính xác, `test` = G0), `v13_trace.py` (TRACE-edge O(nnz), `test` = G0 khớp `forward_edge`) |
| Lập lịch | `research/sched/plan.py` (thử 1–3 lane mỗi VM L4; loại `T4_ONLY`), `orchestrate.py`, `gpu_dispatch.py` (sửa A96) |
| Job list | `research/sched/waves/jobs_v13rest.txt`, `jobs_v14a98.txt`, `jobs_v15a/b1/b2/b3.txt`, `jobs_v13trace*.txt` |
| Kết quả | `research/pilots/out_v10/{fuse,mexp,mexp2}`, `out_v10/gate_summary.json`, `w1_summary.json`, `out_v12/tf/`, `out_v13/trace/`, `out_r3/synth/` |

## 0.8 Trạng thái lúc bàn giao (06/12)

- Mọi đợt đã xong và đã nhập: v13rest, v14a98 (5 job Boreas chạy lại), v15a/b1/b2/b3 (ô thiếu), v13trace + v13trace2.
  Không còn orchestrator, script nền hay tác vụ hẹn giờ nào đang chạy.
- Scratchpad (`$SP`) chứa state các đợt, token (`$SP/secrets/accounts.tsv`) và output Kaggle thô; có thể mất khi đổi
  container. Mọi kết quả đã nhập vào repo.
- **Ba việc tiếp theo (đề xuất, cần người dùng duyệt):**
  1. Viết bài 1 (RA-L / ICRA / IROS) và T-RO với các claim đã [V] (F57–F60, F66, F68) + phần cơ chế (F71, F76, F78).
  2. Nếu tiếp tục hướng A\*: mô hình nhiễu học được cho TRACE (TRACE-E1/E2): đỉnh similarity trôi theo nút lân cận,
     tương quan không gian của nhiễu (â hiện bị đẩy lên vì similarity các nút cạnh vị trí đúng tương quan), đánh giá trước
     trên R3 mở rộng (nhiễu tương quan không gian) rồi mới lên dữ liệu thật; khoá addendum L trước.
  3. Hiệu chỉnh mô hình chi phí (A98) và (tuỳ chọn) trích CaseNet cho oxford / msls / nordseg5, MegaLoc cho 4s nếu cần
     lấp các ô V10-C còn thiếu (không đổi kết luận đã có).

## 0.9 Đánh giá A\* cập nhật (ý kiến Claude, [H])

- **RA-L / ICRA / IROS, T-RO:** đủ (như v9) và có thêm phần cơ chế có kiểm soát (R3 oracle, W1, dose-response).
- **CVPR / ICCV / ECCV / RSS:** vẫn chưa. Lý do mới: mọi thành phần "bằng chứng" thất bại trên dữ liệu thật (V10, V12,
  V13). Câu trả lời trung thực cho reviewer #1 ("cái gì mới?") hiện là: (i) đánh giá nghiêm ngặt + (ii) giải thích cơ
  chế (bằng chứng vs suy luận) có mô phỏng oracle và can thiệp có kiểm soát + (iii) giới hạn được đo: luật cập nhật tối
  ưu đã biết, cái thiếu là mô hình nhiễu của similarity thật.
- **Không làm nữa (bổ sung §4.5):** fusion descriptor thứ hai không cổng; đa trải nghiệm 2 bản đồ; kernel dính; hiệu
  chỉnh 0 nhãn với descriptor yếu; điều kiện hoá không nhãn trên bản đồ (ctr / pw / dba / rs); innovation mức nút; TRACE
  AR(1) theo nút trên dữ liệu thật.

---

# Phần 1 — Khoa học (giữ từ v9; cập nhật V10–V13 ở Phần 0)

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

# Phần 3 — Trạng thái và resume (trạng thái v9 để đối chiếu; trạng thái hiện tại ở §0.8)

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
