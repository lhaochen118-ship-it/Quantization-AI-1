# MASTER EXECUTION PLAN v1.1 — PHẦN BỔ SUNG, HOÀN THIỆN VÀ MỞ RỘNG (HMM-Core Localization)

*Bổ sung cho `research/tai_lieu_goc/HMM_Core_Localization_Master_Execution_Plan_v1.0.pdf` (người dùng, 29/11/2026).
File này **không thay thế** v1.0. Mọi Phase A–D, nguyên tắc §II, quy trình §IV và thứ tự ưu tiên §V của v1.0 giữ nguyên.
File này làm ba việc:*

1. *đối chiếu v1.0 với trạng thái thật của nhánh `hmm-core-localization` (HEAD `6887d09`, kiểm ngày 30/11/2026; sau đó merge thêm bộ bàn giao `READ_ME_FIRST.md` + `handoff/` của commit `ae5d276`, nội dung nhất quán với file này, xem §8);*
2. *bổ sung những chi tiết thực thi mà v1.0 còn để mở (cách làm, tiêu chí định lượng, test);*
3. *mở rộng thêm các nhánh nghiên cứu và thí nghiệm mới. Mỗi nhánh có giả thuyết, thiết kế, tiêu chí đặt trước và chi phí.*

*Quy ước:*

- *Mức bằng chứng theo `AGENTS.md`.*
- *Mục ghi **[kiểm 30/11]** đã được kiểm trong phiên này bằng lệnh đọc registry/code. Phiên này không chạy HMM mới.*
- *Mục ghi [H] là giả thuyết hoặc suy luận từ đọc code, chưa chạy.*
- *ID mới: A37–A45 (issue), H24–H34 (giả thuyết), E38–E51 (thí nghiệm). ID cũ giữ nguyên nghĩa.*

---

## 0. Tóm tắt điều hành (10 dòng)

1. Các con số trạng thái của v1.0 đều khớp HEAD:
    - registry 509 run (491 ok / 17 superseded / 1 invalid);
    - 195 run `nogit`;
    - đúng 4 run có NaN (A24).
2. Có **7 vấn đề toàn vẹn / thống kê mới** mà v1.0 chưa nêu (§1):
    - (a) 98/131 ô E18 có ≥ 2 run `ok`; bảng chọn "dòng ok cuối file", không chọn theo phiên bản code;
    - (b) nhiều dataset chỉ có 2–5 sequence test, nên CI bootstrap theo sequence không đáng tin;
    - (c) `hmm.forward` có thể **âm thầm reset** khi khối lượng xác suất suy biến. Đây có thể là gốc chung với A24;
    - (d) nhánh `single+geo` của E34 được hưởng ứng viên do HMM tìm ra;
    - (e) NLL/ECE của SeqSLAM dùng nhiệt độ cố định (×5), không hiệu chỉnh;
    - (f) các họ ứng viên trong bộ chọn có lưới khác nhau, nên việc lấy min NLL in-sample thiên vị họ có lưới lớn.
    - (g) run không lưu dữ liệu theo frame / block, nên không thể tính lại thống kê từ registry (A45).
3. Phase A được bổ sung:
    - một **"current view" dẫn xuất** cho registry (không sửa lịch sử);
    - thuật toán phân loại provenance cho 195 run `nogit`;
    - quy tắc "đơn vị suy luận tối thiểu";
    - kiểm định **non-inferiority** thay cho đếm điểm;
    - meta-analysis theo dataset thay cho đếm ô.
4. Phase B được bổ sung theo nguyên tắc **"tính lưới một lần, chọn nhiều cách"**: mỗi ô lưu ma trận NLL theo (cấu hình × sequence calibration). Cross-fit, quy tắc 1-SE, độ ổn định bootstrap và stacking đều tính hậu kỳ, gần như không tốn thêm CPU.
5. IMM được làm rõ thành một **phép phân rã kiểm định được**: lợi ích của ME đến từ quan sát vận tốc tức thời (IMM stay=0) hay từ tính bền của chế độ (stay > 0)? Ngoài ra có một biến thể "HMM-native BMA": thêm kernel cố định làm một mode vận tốc. Biến thể này có thể bỏ được việc chọn cứng.
6. Phase B cần một **tập xác nhận chưa từng nhìn**. Boreas có 29 traversal, E18 mới dùng 8. Các traversal còn lại là ứng viên test xác nhận sạch.
7. Phase D: phần lớn câu hỏi về lan truyền hình học **trả lời được chỉ bằng CPU**, trên output k09 đã có trong repo (74 904 cặp RobotCar + CMU): tách nhánh ứng viên, quét độ thưa, hình học kích hoạt theo VoI, tiêm bằng chứng sai, LLR hình học có điều kiện. GPU chỉ cần sau đó, cho 4Seasons, Oxford và MSLS. Riêng phần này không cần mô hình 3D.
8. Có 11 giả thuyết mới (H24–H34) và 14 thí nghiệm mới (E38–E51), xếp hạng theo giá trị thông tin / chi phí (§6).
9. Sprint 0 **chạy được ngay trong container này, không cần token hay dữ liệu**: audit registry, current view, code thống kê mới (test trên dữ liệu tổng hợp), H2 / gain chuẩn hoá trên điểm ước lượng. Từ Sprint 1 cần feature bank, nên cần `accounts.tsv` của người dùng.
    - **Giới hạn [kiểm 30/11]:** `runs/<id>/metrics.json` chỉ lưu số tổng hợp và CI so với `hmm_fixed`, không lưu dữ liệu theo frame hay theo block (A45). Vì vậy đếm lại non-inferiority so với single, meta-analysis có SE và p-value bootstrap **không làm được từ registry**. Chúng cần đánh giá lại. Đề xuất: mọi run từ nay lưu *thống kê đủ theo khối con* (A3-g), và đợt E38 sẽ tạo ra chúng.
10. Môi trường container mới thiếu `scipy` / `scikit-learn`, nên G0 lỗi import. Sau khi cài, G0 PASS 4/4 và test bộ lập lịch PASS. Cần pin `requirements.txt` (A40).

---

## 1. Đối chiếu v1.0 với HEAD — [kiểm 30/11]

| # | v1.0 nói / giả định | Thực tế trên HEAD | Hệ quả cho kế hoạch |
|---|---|---|---|
| 1 | 509 run: 491 ok, 17 superseded, 1 invalid | Khớp. Không trùng `run_id` | — |
| 2 | 195 run `nogit` | Khớp. Cả 195 có `remote_kernel` + `remote_run_id`, nên truy vết được (A2-d) | phân loại provenance khả thi |
| 3 | A24: 4 run (059, 061, 110, 113) | Khớp, đúng 4 run có metric không hữu hạn, đều ở `ORACLE_motion.NLL`. Run `20261127-061`: ORACLE R@1 0.352 < single 0.418, trong khi oracle phải ≥ fixed (0.652): **vô lý** | A24 không chỉ là NaN NLL; R@1 của ORACLE cũng hỏng |
| 4 | "Các run superseded nhưng vẫn được dùng trong bảng" | Ngược lại mới là rủi ro chính: **131 ô E18, trong đó 98 ô có ≥ 2 run `ok`**, nhưng chỉ 17 run mang nhãn `superseded`. `make_tables.py` và `make_all_results.py` lấy "run ok **cuối cùng theo thứ tự dòng**". Thứ tự dòng là thứ tự merge, không phải thứ tự phiên bản code (run Kaggle merge muộn có thể build từ code cũ) | **A37**: cần current view tường minh |
| 5 | CI = paired sequence-block bootstrap | Số đơn vị test (sequence/traversal) theo dataset: **qut-sb 2, stlucia 3, 4s2 4, oxford 4, qut-gp 4, boreas 5, nclt 5**, brisbane 10, kitti 11, 4s 16, nord 18 (= 6 vùng × 3 mùa, **không độc lập không gian**), nordseg1 20, 4s3 43, cmu 86, rc 134, msls-sf 193, msls-cph 345 | **A38**: CI percentile với ≤ 5 đơn vị là vô nghĩa. Một số CI đã báo dựa trên 4 đơn vị (countryside = 4s2 ở F15, F21) |
| 6 | C4: mỗi run có commit, code SHA, config, RAM, manifest, log | Registry chỉ có `compute.{platform, minutes}` (507/509 dòng). Không có `config_hash`, `code_sha`, RSS, manifest hay log path. Cấu hình đầy đủ chỉ nằm trong `runs/<id>/metrics.json` (`sel`). Runner CPU mới có ghi build commit + code sha trong manifest, nhưng **chưa vào registry** | **A39**: schema v2 cho run mới, sidecar cho run cũ |
| 7 | G0 chạy được | Container mới: `ModuleNotFoundError: scipy`. Sau `pip install scipy scikit-learn`: G0 PASS 4/4, `test_sched.py` PASS | **A40**: pin môi trường |
| 8 | Bộ chọn v1 "chủ yếu dựa NLL calibration" | Phân bố lựa chọn trên 131 ô hiện hành: hmm_fixed 76, LV+ME+IA 40, LV+ME 13, LV 2. Leak chọn: 1e-3 75, 0.03 15, 0.1 8, **0.3 ở 28 ô**, 1.0 (fallback ảnh đơn) 2; 3 ô chưa có bước leak (O1) | leak 0.3 ở 28 ô là gần "nửa ảnh đơn". Phase B phải giải thích |
| 9 | B2: so IMM với LV | Lưới **không đồng nhất**: `e07_motionev` (bộ chọn) β ∈ {.2, .35, .5, .75, 1}, vstd ∈ {.3, .6, 1}; `e15_vmodels` (IMM) β ∈ {.2, .35, .5, 1}, vstd ∈ {.6, 1, 1.5}. Số cấu hình mỗi họ: fixed ≤ 60–75, LV 30, LV+ME 90, IA 25 (trên nền LV+ME); leak chọn ở bước thứ hai trên **cùng** calibration | **A41**: selection optimism. Chưa so được IMM với bộ chọn |
| 10 | A24: "xác định vì sao ORACLE tạo NaN" | Đọc code [H]: `hmm.forward` có guard `if not isfinite(Z) or Z <= 0: fresh()`. Nó âm thầm reset về prior đều, **không đếm, không log**. `forward_kernel_seq` (ORACLE) không có guard này. Khi có leak > 0, Z chỉ = 0 hoặc NaN nếu emission có giá trị không hữu hạn. Vậy nếu gốc A24 là hàng emission NaN/−inf, thì **mọi phương pháp khác trên cùng ô đã reset âm thầm** ở các frame đó. Thêm nữa, ORACLE chỉ chạy trên episode test đầu tiên và luôn dùng emission τ | **A42**: phải đo số lần guard kích hoạt trên mọi ô |
| 11 | D1: "kiểm implementation geometric verification" | `e18_geofusion.py`: ứng viên = top-5 single ∪ top-5 HMM (`candidates_local.json`, 5–10 ứng viên/query). `single+geo` được chấm trên **tập hợp** này, tức là baseline được hưởng ứng viên HMM tìm ra. `g` fit **biên** P(đúng \| inlier), không có điều kiện theo điểm ngoại quan, đúng loại rủi ro A20. w = 16 ở biên lưới | **A43**: tách nhánh. Làm được hậu kỳ trên output k09 sẵn có |
| 12 | B5: so NLL/ECE/CW với SeqSLAM | SeqSLAM không có xác suất. Code tạo posterior bằng `softmax(5 · score)` với hệ số 5 cố định, không hiệu chỉnh. Mọi so sánh NLL/ECE với SeqSLAM (ví dụ F03 "NLL 0.09 vs 5.7") vì vậy là so với một baseline chưa hiệu chỉnh | **A44**: SeqSLAM-calibrated (τ fit trên calibration) hoặc ghi "n/a" |
| 13 | Tài liệu nhất quán | Ví dụ mâu thuẫn số giữa tài liệu cho cùng một ô: F04 ghi nord-tw SALAD LV+ME+IA **0.902** (run −020/−021, trước A25/A26); `handoff_v4/02` P5 ghi **0.915** (run 20261128-333). Tương tự NetVLAD 0.820 vs 0.827 (run 20261128-316). F04 chưa được đánh dấu "đã bị thay" | A5: cần bộ kiểm số liệu tự động `check_findings.py` |
| 14 | `metrics.json` | Python ghi `NaN`, không phải JSON chuẩn (RFC 8259) | A2-b |
| 15 | A3: tính lại CI, Holm, effect size | `metrics.json` của E18 chỉ chứa số tổng hợp (R@1, NLL, ECE, Brier, CW, AUROC, AURC, n, n_seq) và CI của hiệu **so với `hmm_fixed`**. Không có vector theo frame, không có tổng theo block. CI so với single hoặc SeqSLAM chưa từng được lưu | **A45**: không thể thống kê lại từ registry. Phải đánh giá lại; thiết kế lưu trữ ở A3-g |

---

## 2. Bổ sung Phase A — Audit (P0, CPU)

### A1+ Audit repository: biến "đọc và đối chiếu" thành kiểm tra tự động

- **`research/audit/check_findings.py`**:
    - trích mọi cặp (số liệu, run_id) trong `FINDINGS.md` và `handoff_v4/0*.md`, rồi so với `registry/runs.jsonl` hoặc `runs/<id>/metrics.json` (dung sai 5e-4);
    - in danh sách lệch kèm phân loại: (i) run đã bị thay, (ii) gõ sai, (iii) số không có run_id;
    - đây là bộ phát hiện "điểm không đồng nhất giữa tài liệu và implementation" mà A1 yêu cầu.
- **Bản đồ kiến trúc tự sinh**:
    - module → experiment_id → số run hiện hành → F-ID dùng nó;
    - phụ thuộc dữ liệu: loader → thư mục feature bank → dataset Kaggle;
    - đưa vào `PHASE_A_AUDIT.md`.
- **Mục cần kiểm thêm trong code**, ngoài danh sách v1.0:
    - guard reset trong `forward` (A42);
    - `forward_kernel_seq` chỉ dùng episode test đầu;
    - `seqslam` dùng softmax(5·s) (A44);
    - hai lưới khác nhau ở e07/e15 (A41);
    - `Bench.evaluate` coi mỗi `seq` là một block, nên 3 mùa Nordland của cùng một vùng tính là 3 block độc lập (A38).

### A2+ Registry và toàn vẹn dữ liệu

**A2-a. Current view dẫn xuất, không sửa lịch sử (A37).**

- `research/registry/overlay.jsonl` (append-only, sửa tay có lý do):

    ```
    {run_id, status_override, superseded_by, reason, issue, date}
    ```

- `research/audit/current_view.py` sinh `research/registry/current.jsonl` (file dẫn xuất, không sửa tay).
- Quy tắc chọn run hiện hành của một ô (experiment, dataset, descriptor, seed, biến thể):
    - run `ok` có **phiên bản code mới nhất**, xác định bằng thời điểm commit của `git_commit`;
    - với `nogit`: thời điểm build suy ra ở A2-d;
    - **không** dùng thứ tự dòng;
    - hoà hoặc không xác định được thì báo lỗi, giải quyết bằng overlay.
- Mọi `make_*.py` và `handoff_v4/make_all_results.py` chuyển sang đọc `current.jsonl`.
- **Bảng "trôi kết quả"**: các ô mà các run `ok` khác nhau lệch > 0.005 R@1. Bảng này cho thấy đợt sửa nào (A22/A25/A26/A32/A33) đã đổi kết luận. Đây là bằng chứng minh bạch có ích cho paper.
- Test `tests/test_registry.py`:
    - mỗi ô có đúng 1 run hiện hành;
    - không có giá trị không hữu hạn trong metric chính của current view;
    - mọi run_id trích trong bảng hoặc báo cáo đều tồn tại và đang hiện hành;
    - `seed` trong `run_id` (`_sN`) khớp trường `seed`;
    - `dataset` / `descriptor` trong `run_id` khớp trường tương ứng;
    - thư mục `artifacts` tồn tại;
    - số trong registry khớp `metrics.json`.

**A2-b. Giá trị không hữu hạn.**

- Run mới ghi `null` và thêm `"flags": {"ORACLE_motion.NLL": "nonfinite:A24"}`.
- Hàng cũ giữ nguyên trong `runs.jsonl`. Overlay đánh dấu hàng chẩn đoán ORACLE của 4 run là `invalid-diagnostic`; các hàng phương pháp chính vẫn `ok`, **trừ khi** A2-c cho thấy A42 ảnh hưởng.
- Bộ đọc registry dùng `json.loads(..., parse_constant=...)` để bắt NaN/Infinity cũ một cách tường minh.

**A2-c. Quy trình xác định gốc A24 (CPU, vài phút sau khi có feature bank `hmm-k01-nordseg`).** Kiểm theo thứ tự từ rẻ đến đắt:

1. Đếm hàng descriptor không hữu hạn hoặc chuẩn ≈ 0 trong `nord_{summer,spring,fall,winter}.npy` (netvlad, salad) và trong `ep.sim()`. Nghi vấn [H]: frame đen hoặc hỏng trong hầm.
2. Chạy lại riêng khối ORACLE với `forward_kernel_seq` có đo đạc: ghi bước t đầu tiên có `b.sum()` = 0 hoặc không hữu hạn, cùng `kidx[t]`, block, giá trị `l.max()`.
3. Kiểm `kid`:
    - kernel tốc độ v với std 0.5 có thể "nhảy" qua khe nối giữa hai block nordseg (vị trí 12 499 → 25 000);
    - kernel cho v = 0 có hợp lệ không;
    - `vals.index(v)` có đúng thứ tự không.
4. Thêm **bộ đếm guard** vào `hmm.forward` (`out["n_guard_reset"]`, `out["first_guard_t"]`). Không đổi số nào. Chạy lại cấu hình đã chọn của 4 ô `nordseg1-tw` và một mẫu 10 ô khác.
    - Nếu bộ đếm > 0, A42 ảnh hưởng hàng chính. Khi đó: liệt kê ô bị ảnh hưởng, sửa đồng loạt (frame có emission không hữu hạn trở thành *bước chỉ dự đoán, không cập nhật*, cho **mọi** phương pháp), chạy lại, ghi ISSUES.
5. Sửa `forward_kernel_seq`: guard giống `forward` cộng bộ đếm. ORACLE chạy trên **mọi** episode test, không chỉ episode đầu. Nếu `kind` khác τ thì ORACLE dùng cùng emission với phương pháp chính.
6. Test hồi quy: chuỗi tổng hợp có một hàng NaN. Mọi hàm forward phải xử lý **giống nhau** và báo bộ đếm.

**A2-d. Phân loại provenance 195 run `nogit` (không tự gán commit nếu không có bằng chứng).**

- Nguồn:
    - `remote_kernel` → thời điểm push phiên bản kernel (Kaggle API, cần token) hoặc log build trong `research/logs`;
    - commit merge chứa run (`git log -S <run_id> -- research/registry/runs.jsonl`);
    - module của experiment (`E18` → `hmmloc/exp/e07_motionev.py` + `hmmloc/*.py`).
- Cửa sổ: [push − 1 h, merge]. Đếm số phiên bản khác nhau của `hmmloc/` trong cửa sổ (`git log --format=%H,%ct -- hmmloc/`).
- Mức tin cậy:
    - **High**: đúng 1 phiên bản code trong cửa sổ **và** tái chạy cho kết quả trùng bit (R@1 bằng tuyệt đối, NLL lệch < 1e-9);
    - **Medium**: 1 phiên bản, chưa tái chạy;
    - **Low**: ≥ 2 phiên bản trong cửa sổ, hoặc cửa sổ không xác định nhưng kết quả trùng một run local;
    - **Unrecoverable**: không có nguồn nào.
- Tái chạy mẫu phân tầng: mỗi họ dataset × mỗi đợt, 1 ô rẻ; khoảng 10–15 ô, phần lớn < 10 phút CPU.
- Output: `research/registry/provenance_nogit.jsonl` (dẫn xuất).

**A2-e. Kiểm tra bổ sung** (đã có trong v1.0, nay thêm phương pháp):

- trùng ô: dùng current view;
- thiếu metric: so với schema theo experiment_id;
- run chưa merge: so `observed.jsonl` / `cpu_manifest.json` của orchestrator với registry;
- khả năng tái lập kết quả quan trọng: mỗi F-ID chính tái chạy 1 ô đại diện.

### A3+ Audit thống kê

**A3-a. Đơn vị suy luận (A38): quy tắc đặt trước.**

| Số đơn vị độc lập n | Cách báo |
|---|---|
| n ≥ 10 | CI bootstrap theo cụm, 10 000 lần lặp cho bảng cuối |
| 5 ≤ n < 10 | CI kèm cờ "few-cluster", cộng **kiểm định hoán vị đổi dấu** chính xác trên hiệu theo đơn vị (2ⁿ hoán vị). Với n = 5, p hai phía nhỏ nhất là 1/16, nên **không thể** đạt 0.05 |
| n < 5 | Không claim ý nghĩa thống kê từ biến thiên giữa traversal. Chỉ dùng **khối con liên tục** trong traversal (A3-b), ghi rõ giới hạn |

**A3-b. Bootstrap khối con có cấu trúc không gian.**

- Cắt mỗi traversal thành khối liên tục dài ℓ_b frame, với ℓ_b ≥ max(2·L_eff, 200 m quy đổi).
- L_eff ước lượng bằng thời gian quên của bộ lọc: half-life của đáp ứng xung (thêm một nhiễu nhỏ vào prior rồi đo thời gian khác biệt posterior giảm một nửa, trên calibration).
- Dùng moving / circular block bootstrap (Künsch 1989; Politis & Romano 1994 [L]), kèm độ nhạy ℓ_b ∈ {0.5, 1, 2} × ℓ_b. Báo nếu kết luận đổi.
- **Phụ thuộc không gian giữa các cụm:** Nordland (3 mùa cùng vùng), CMU (nhiều ngày cùng slice), Boreas / St Lucia / Brisbane (nhiều traversal cùng tuyến). Bootstrap **hai tầng**: lấy lại vùng / đoạn tuyến, rồi lấy mọi điều kiện của vùng đó.

**A3-c. Claim "không thua ảnh đơn" là claim non-inferiority.**

- Phát biểu: "OURS không kém single quá δ = 0.005" ⇔ cận dưới CI 95 % (một phía) của Δ R@1 > −0.005 (TOST, Schuirmann 1987 [L]).
- Đếm lại 123/126 (hiện là điểm ước lượng) theo tiêu chí này, chia ba loại: *non-inferior đã chứng minh / không kết luận được / thua*.
- Thắng / hoà / thua với SeqSLAM cũng phân theo CI:
    - thắng: cận dưới > 0;
    - thua: cận trên < 0;
    - còn lại: hoà hoặc chưa kết luận, có vùng tương đương ±0.005.

**A3-d. Gộp qua ô: đơn vị là dataset (route), không phải ô.**

- Hiệu ứng mức dataset = trung bình qua descriptor. Descriptor không phải mẫu độc lập.
- Gộp qua dataset bằng **meta-analysis hiệu ứng ngẫu nhiên** (DerSimonian–Laird hoặc REML [L]). Báo τ², I² và **khoảng dự báo** (mức lợi kỳ vọng trên một dataset mới). Khoảng dự báo trả lời trực tiếp câu "khả năng tổng quát".
- Thêm kiểm định dấu qua khoảng 15 route độc lập.

**A3-e. Họ giả thuyết cho Holm (đặt trước).**

- Các họ:
    - F1: OURS vs single (non-inferiority, mỗi dataset một phép thử);
    - F2: OURS vs SeqSLAM causal;
    - F3: OURS-offline vs centred;
    - F4: selector v2 vs v1;
    - F5: hình học.
- p-value lấy từ bootstrap (tỉ lệ lần lấy lại vượt 0, nhân 2) hoặc hoán vị. **Không** lấy từ xấp xỉ chuẩn của CI như `stats_holm.py` hiện nay.

**A3-f. Định nghĩa metric cần audit.**

- **NLL**: clip 1e-6 nên trần 13.8 mỗi frame. Báo tỉ lệ frame bị clip, vì vài frame bị clip có thể chi phối trung bình. Báo thêm median NLL.
- **ECE**: hiện là 15 bin đều. Thêm bin đều khối lượng và biểu đồ reliability có số mẫu từng bin. Không dùng ECE đơn lẻ.
- **R@1**: chỉ tính frame có positive. Báo `n` bị loại mỗi ô. Kiểm tỉ lệ loại không khác nhau giữa các phương pháp (cùng hàng, nên đúng theo thiết kế).
- **SeqSLAM (A44)**: thêm baseline **SeqSLAM-calibrated**, tức τ_seq fit trên calibration theo NLL. Mọi so sánh NLL / ECE / CW với SeqSLAM dùng bản này. Nếu không, ghi "n/a".
- **Seed**: dữ liệu thật chỉ có 1 seed. Bất định đến từ bootstrap. Seed bootstrap cố định (0) là đúng, nhưng nên báo độ nhạy với 2 seed bootstrap khác cho các claim sát ngưỡng.

**A3-g. Lưu thống kê đủ theo khối con (A45).**

- Bootstrap theo cụm của một trung bình chỉ cần, cho mỗi khối: số frame, Σ đúng, Σ NLL, Σ CW (và Σ cho từng bin ECE nếu cần). Thống kê lấy lại = Σ tổng / Σ số frame trên các khối được rút.
- Vì vậy mỗi run (mọi phương pháp trong run) lưu `blockstats.npz`: một hàng cho mỗi **khối con 50 frame liên tục**, kèm `seq_id`, `region_id` (vùng / đoạn tuyến), `condition`.
    - Từ đó dựng được mọi thiết kế ở A3-a/b/c/d/e (cụm theo sequence, theo vùng, khối con với ℓ_b là bội số của 50, hai tầng) mà không chạy lại HMM.
    - Kích thước: cmu khoảng 300 khối × 8 phương pháp × 5 số, cỡ chục KB. Commit vào git được.
- Đặt vào `Bench.evaluate` (một chỗ), áp dụng cho E18 / E37 / E38 và các thí nghiệm mới.
- Hệ quả lập kế hoạch: đếm lại non-inferiority và meta-analysis của Phase A được làm **ngay khi có đợt đánh giá lại đầu tiên**. Hoặc là đợt E38, hoặc là một đợt "chỉ đánh giá" với cấu hình đã chọn ghi trong `metrics.json` (`sel`), rẻ hơn nhiều vì bỏ qua phần tìm lưới.

### A4+ Giả thuyết chưa giải quyết: thiết kế cụ thể

| H | Câu hỏi | Thiết kế (dữ liệu chỉ calibration nếu dùng GT) | Tiêu chí | Chi phí |
|---|---|---|---|---|
| **H2** + **H28** (mới) | Lợi ích hình chữ U ngược theo độ chính xác ảnh đơn, hay chỉ là hiệu ứng trần? | (1) Trên current view E18: mô hình hỗn hợp Δ = a + b·x + c·x², x = R@1 single, intercept ngẫu nhiên theo dataset; hiệp biến: nhóm chế độ (§3-B4), độ dài sequence. (2) **Gain chuẩn hoá** g = Δ / (1 − x), tức tỉ lệ lỗi còn lại được sửa. Nếu g gần như phẳng trong mỗi chế độ, thì chữ U ngược chủ yếu là hiệu ứng trần (H28). (3) Leave-one-dataset-out | H2 đạt: c < 0, CI loại 0, đỉnh trong [0.3, 0.8], gain ≤ 0.02 khi x ≥ 0.95. H28 đạt: hệ số của x trên g có CI chứa 0 trong ≥ 3/4 nhóm chế độ | **Chỉ registry**, vài phút, chạy ngay được |
| **H5** | ρ̂ tăng khi stride giảm. Trạng thái 29/11: `[S+] partial` (dose-response gián tiếp qua R@1 của β = 1 trên 1 dataset; ρ̂ **chưa đo trực tiếp**) | Trên calibration: residual LLR tại node đúng (GT, chỉ chẩn đoán), ACF trễ 1 theo sequence, cho nordseg1/2/5, cmu / cmu-q3 / cmu-q6, 4s, nord. So với 3 ước lượng **không nhãn** (I10): ACF của chuỗi 1 − cos (proxy IA hiện tại), ACF của điểm top-1, ACF của margin top-1/top-2 | ρ̂ ≥ 0.3 ở stride 1 trên ≥ 3 dataset, có dose-response đơn điệu | CPU, nhỏ |
| **H6b** | β = 1/VIF(ρ̂, L_eff) có gần β* không | β* đã có trong `sel` của từng run. **Vấn đề độ phân giải:** lưới β hiện tại {0.2, 0.35, 0.5, 0.75, 1} có bước 0.15–0.25, lớn hơn ngưỡng 0.1 của H6b, nên kiểm H6b ngay là **không đủ độ phân giải**. Cần chọn lại β trên lưới mịn (bước 0.05) chỉ trên calibration, cho khoảng 20 ô | \|β_VIF − β*\| ≤ 0.1 ở ≥ 80 % ô | CPU, khoảng 20 job ngắn |
| **H10** (I01) | Lỗi do emission hay do transition? | 2×2: emission thật / oracle × transition thật / oracle, cộng single. **Emission oracle** = vector similarity tổng hợp i.i.d. theo thời gian, lấy từ phân phối match / non-match của calibration, sao cho R@1 một frame bằng thật. Nó giữ độ chính xác biên, bỏ tương quan và cấu trúc aliasing. **Transition oracle** = kernel theo vận tốc GT. Dữ liệu: nord-tw s1, 4s3, cmu, rc | Đo ΔNLL, ΔR@1, tương tác B×C. H10 đạt nếu oracle-emission giảm lỗi nhiều hơn oracle-transition trên ≥ 3/4 dataset | CPU, 4 dataset × 2 descriptor |
| **H9** (I06) | Hiệu chỉnh hubness có giảm lock-in? | CSLS: s′ = 2s − r_q − r_j, với r là trung bình top-k similarity (k chọn trên calibration). Đo lock-in bằng taxonomy T4.1 | giảm lock-in ≥ 30 %, R@1 không giảm > 0.005 | CPU, nhỏ |
| **H13** | Chuyển giao giữa dataset | Đã đạt 4/4 ô (E21, P15) nhưng mới có 2 dataset × 2 descriptor. Đã ghi `[S+] (2 datasets)` vào HYPOTHESES ngày 29/11 (commit `8514993`). Mở rộng: cấu hình chọn trên các dataset *khác* (gộp) rồi áp cho mỗi dataset đích. Mỗi ô 1 run | ≥ 50 % lợi ích in-domain trên ≥ 75 % ô | Kaggle CPU |
| **H19** | Recovery | Hoãn sang E50 (Phase C/D), sau khi selector v2 xong | — | — |

### A5+ Tài liệu

- F04: **không sửa số** (giữ lịch sử). Thêm dòng ghi chú "số ở F04 là run trước A25/A26; số hiện hành ở F08, P5 (run 20261128-316, -333)".
- HYPOTHESES: chuẩn hoá cột Status. H20, H21, H22, H23 đang ghi trạng thái trong cột Statement nhưng `[H]` trong cột Status. (H5, H13 đã được đồng bộ ngày 29/11.) Thêm H24–H34 (§6) khi khoá Phase B.
- STATE: "Next 3 tasks" vẫn là của 28/11, cần thay.
- `research/reports_tmp_tables.md` (O12): đã chuyển vào `research/archive/` ngày 29/11 (commit `8514993`).

### Exit criteria Phase A (định lượng thêm cho v1.0)

1. Current view có 0 giá trị không hữu hạn ở metric chính. A24 có gốc được xác định kèm test hồi quy. Bộ đếm A42 đã chạy trên ≥ 10 ô.
2. `current.jsonl` sinh được. Mọi bảng báo cáo tái sinh được từ nó, trùng bit hoặc có danh sách khác biệt được giải thích.
3. 195 run `nogit` được phân loại. Ít nhất 10 run đã tái chạy.
4. `check_findings.py` PASS, hoặc có danh sách ngoại lệ được giải thích.
5. `PHASE_A_STATISTICAL_AUDIT.md` liệt kê đơn vị suy luận theo dataset, các claim CI bị hạ cấp, và kết quả đếm lại non-inferiority.
6. `PHASE_A_HYPOTHESIS_REVIEW.md`: H2, H5, H6b, H9, H10, H13, H19 mỗi giả thuyết có trạng thái và đặc tả thí nghiệm theo mẫu §4.1 của v1.0.

---

## 3. Bổ sung Phase B — Model Selector v2

### B0. Ba nguyên tắc thiết kế mới

1. **Tính lưới một lần, chọn nhiều cách.**
    - Mỗi ô chạy lưới cấu hình của **mọi** họ ứng viên một lần trên calibration.
    - Lưu `calib_matrix.npz`: NLL, R@1, CW theo từng (cấu hình × sequence calibration), cùng event-mass theo frame của cấu hình tốt nhất mỗi họ.
    - Các bộ chọn S1–S4 (B3) là phép tính hậu kỳ trên ma trận này. Không chạy lại HMM cho từng bộ chọn.
    - Test chạy **một lần cho mỗi cấu hình được chọn** (≤ 1 lần cho mỗi bộ chọn mỗi ô).
    - Kích thước: khoảng 300 cấu hình × ≤ 120 sequence × 3 số thực, không đáng kể.
2. **Lưới chung**:
    - khai báo một chỗ (`hmmloc/exp/grids.py`), băm vào `protocol_lock.json`;
    - e07 và e15 dùng cùng β, vstd, γ, stay và leak;
    - leak là siêu tham số **bên trong** mỗi họ, không chọn ở bước thứ hai trên cùng dữ liệu (A41).
3. **Chặn rò rỉ test bằng code, không bằng lời hứa.**
    - Trong hàm chọn, `Episode.rows("test")` bị monkeypatch để raise.
    - Test `tests/test_selector.py::test_no_test_access` chạy bộ chọn trên dữ liệu tổng hợp và khẳng định không có truy cập test.

### B1 / B2. Tập ứng viên mở rộng và giả thuyết chính xác cho IMM

| ID | Họ | Ghi chú |
|---|---|---|
| M0 | single (τ hiệu chỉnh) | = HMM suy biến leak = 1, β = 1 (fallback A32b) |
| M1 | fixed kernel (+ leak) | baseline nội bộ |
| M2 | LV (adjacent sticky) | chuyển bin chỉ sang bin kề: từ đứng yên đến v_max cần ≥ K − 1 bước, nên **phản ứng chậm sau khi dừng** [H] |
| M3 | LV+ME | |
| M4 | LV+ME+IA | |
| M5 | IMM+ME (stay ∈ {0, 0.5, 0.9}, γ ∈ {0, 0.25, 0.5, 1}) | trộn về phân phối vận tốc calibration P0 |
| M5b | STOP+ME | tuỳ chọn: E18c cho kết quả lẫn lộn |
| M6 | Stacking / BMA | tổ hợp các họ trên, không phải một mô hình |
| M7 (mới) | **LV/IMM + mode "rộng"** | thêm kernel cố định đã chọn của M1 làm **một bin vận tốc bổ sung** trong IMM (xem S5) |

Kết quả đọc code `mixing_velocity` (`hmm.py`):

- P(k′|k) = stay·I + (1 − stay)·P0, nên mỗi hàng có tổng 1 ✓.
- Với **stay = 0**: dự đoán là Σ_k′ P0(k′)·A_k′, rồi ME tại t cân lại bin k′ theo N(m_t; μ_k′, σ). Kết quả là một **kernel hỗn hợp có trọng số theo quan sát tức thời**: p ∝ Σ_k′ P0(k′)·p(m_t | k′)·A_k′.
    - Với γ = 0, nó đúng bằng kernel hỗn hợp cố định. IMM *lồng* M1-mixture **chỉ khi γ = 0**. Vì vậy γ = 0 phải có trong lưới.
- Với **stay > 0**: thêm tính bền của chế độ vận tốc.

Từ đó có giả thuyết kiểm định được cho IMM:

- **H24a (phân rã ME):** trên chế độ G1 (vận tốc thay đổi), phần lớn lợi ích LV+ME so với fixed đến từ *quan sát vận tốc tức thời* (IMM stay = 0, γ > 0), không đến từ tính bền (stay > 0).
    - Dự đoán: R@1(IMM stay = 0, γ > 0) ≥ R@1(fixed) + 0.5·[R@1(LV+ME) − R@1(fixed)] trên ≥ 2/3 ô G1.
    - Ở G0/G3 (vận tốc đều): IMM stay = 0 không thua fixed quá 0.005, vì nó lồng fixed.
- **H24b (độ trễ sau khi dừng):** sau một đoạn dừng thật (4s3) hoặc tổng hợp (nord-tw), số frame đến khi posterior vận tốc đạt bin đúng: M2 (adjacent) > M5 (IMM).
    - Đo trên calibration với GT tốc độ (chỉ chẩn đoán).

Test implementation (bắt buộc trước khi chạy):

- `IMM(stay=0, γ=0)` == kernel `Σ P0(k) A_k` dựng thủ công, sai khác ≤ 1e-12 trên ví dụ nhỏ.
- Hàng P(k′|k) có tổng 1.
- `stop_aware_velocity` có hàng tổng 1 với mọi stop_index.
- Chuỗi tổng hợp dừng → đi → nhanh: posterior vận tốc theo đúng thứ tự.

### B3. Các bộ chọn (đăng ký trước; **S3 là bộ chọn chính**, các bộ khác là phân tích độ nhạy)

| ID | Bộ chọn | Mô tả |
|---|---|---|
| S1 | v1 (tham chiếu) | argmin NLL calibration in-sample, rồi chọn leak ở bước hai. Tái lập đúng lựa chọn của registry trên 3 ô (test hồi quy) |
| S2 | Cross-fit + 1-SE | K = 5 fold theo sequence calibration. Nếu ≤ 5 traversal: leave-one-traversal-out. Nếu chỉ 1 traversal (4s3): khối con liên tục ≥ 2·L_eff, kèm ghi chú giới hạn. **Vòng trong**: chọn siêu tham số mỗi họ trên K − 1 fold. **Vòng ngoài**: NLL out-of-fold (OOF) mỗi họ. Chọn họ có OOF NLL nhỏ nhất. Trong phạm vi 1 SE thì lấy họ **đơn giản hơn** theo thứ tự M0 < M1 < M5(stay=0) < M3 < M5 < M4 < M2. Sau đó fit lại siêu tham số trên toàn bộ calibration (Varma & Simon 2006; Cawley & Talbot 2010 [L]) |
| **S3** | S2 + chặn non-inferiority | Như S2, nhưng chỉ xét các họ có OOF R@1 ≥ OOF R@1(M1) − 0.005; nếu không họ nào thoả thì dùng M1, rồi M0. Nhắm thẳng vào N8 (NLL chọn đúng nhưng mất R@1) |
| S4 | Stacking | Trọng số w trên simplex, tối đa hoá Σ_t log Σ_m w_m·e_{m,t} (e = event-mass OOF) trên calibration (Yao, Vehtari, Simpson, Gelman 2018 [L]). Posterior cuối = Σ w_m p_m (linear pool). R@1 = argmax của posterior gộp. **Tính chất:** do log lõm, log-score của pool ≥ Σ w_m log e_m, tức không tệ hơn trung bình có trọng số (trên dữ liệu fit) |
| S5 | **BMA bên trong HMM** (nhánh nghiên cứu, H25) | Thêm chỉ số mô hình m vào trạng thái: z_t = (j, k, m), m ∈ {kernel rộng cố định, các bin vận tốc}, với chuyển m dính kiểu IMM. Đây là dynamic model averaging *trong* HMM: đúng tinh thần "HMM là lõi". Có thể cài **không sửa `hmm.forward`**: thêm kernel M1 vào `kernels` như một bin, đặt P0 và `mixing_velocity`. Điều kiện: mọi m dùng **cùng emission và cùng β**, nếu không thì likelihood không cùng thang |

Vì sao **không** dùng BMA tĩnh theo marginal likelihood:

- emission là potential τ có temper β, và β khác nhau giữa các mô hình;
- nên "evidence" p_m(o_{1:T}) không có cùng chuẩn giữa các mô hình;
- trọng số BMA vì vậy không có nghĩa.

Stacking (S4) và BMA trong HMM (S5) tránh được vấn đề này. Ghi điều này vào `PHASE_B_SELECTOR_DESIGN.md`, coi như trả lời cho mục B3 "Phương án 2" của v1.0.

### B4. Phân tầng chế độ (bổ sung cho 4 nhóm của v1.0) và bộ dự báo chế độ

| Nhóm | Dataset | Ghi chú |
|---|---|---|
| G0 đồng bộ khung hình (thuận lợi) | nord, nordseg1/2/5, qut-gp, qut-sb, stlucia | báo **riêng** (F23) |
| G1 vận tốc thay đổi / dừng | 4s, 4s2, 4s3, nord-tw, nordseg1-tw, brisbane, oxford | nơi đặt claim chính (05 §2) |
| G2 đồ thị không gian | msls-cph, msls-sf | |
| G3 thay đổi ngoại hình lớn, vận tốc đều | cmu (+ q3 / q6), boreas, nclt | |
| G3s **sequence ngắn** | rc (median khoảng 8–9 frame; cold-start chiếm 155/268 lỗi) | v1.0 xếp RobotCar vào nhóm 4. Nên tách, vì đặc trưng chi phối là độ dài sequence, không phải ngoại hình |
| G4 revisit / off-map | kitti (nclt một phần) | |

**Bộ mô tả chế độ không nhãn**, tính trên calibration (GT chỉ dùng trong calibration, được phép):

- D1: tỉ số dịch chuyển / khoảng cách node (median `true_speed` theo đơn vị node; F16 cho thấy đây là biến quyết định);
- D2: hệ số biến thiên vận tốc (CV);
- D3: tỉ lệ frame đứng yên (change < κ);
- D4: độ dài sequence median;
- D5: loại đồ thị (chuỗi hay không gian);
- D6: NLL / R@1 ảnh đơn trên calibration;
- D7: ACF trễ 1 của chuỗi change (proxy ρ̂);
- D8: tỉ lệ off-map trên calibration (posterior null).

Thí nghiệm E41 dùng bộ mô tả này để trả lời câu "có dự đoán trước được khi nào HMM có lợi không" (C5 của v1.0) và tiêu chí B6 số 4 ("giải thích vì sao chọn").

### B5. Metric bổ sung

- **Tần suất và độ ổn định lựa chọn:**
    - bootstrap các sequence calibration (B = 200), lặp lại bộ chọn;
    - báo tỉ lệ họ trội, entropy và tỉ lệ lật;
    - toàn bộ tính hậu kỳ trên `calib_matrix`.
- **Regret của lựa chọn** (chỉ để báo cáo, test **không** được dùng để chọn):
    - NLL_test(chọn) − min_m NLL_test(m), và tương tự cho R@1;
    - cho biết bộ chọn mất bao nhiêu so với oracle.
- **Chi phí:** ms/frame của từng họ; chi phí chọn = số cấu hình × thời gian chạy calibration.
- **SeqSLAM-calibrated** (A44) cho mọi so sánh NLL / ECE / CW.

### B6. Tiêu chí thành công: định lượng hoá 5 tiêu chí của v1.0 (đặt trước, không đổi sau khi xem test)

1. **Non-inferiority với single:** cận dưới CI 95 % của (v2 − single) R@1 > −0.005 trên ≥ 95 % số ô có ≥ 10 đơn vị. Không ô nào có điểm ước lượng < −0.005.
2. **Thua SeqSLAM causal** (thua theo CI, A3-c): số ô thua ≤ số ô thua của v1 *đo bằng cùng quy tắc*. Phải tính lại cho v1 trước. Báo thêm số đếm theo điểm ước lượng (tham chiếu 18/126).
3. **Không làm xấu hiệu chỉnh:** trên mọi dataset, NLL(v2) ≤ 1.02 × NLL(v1) và CW@0.9(v2) ≤ CW@0.9(v1) + 0.005.
4. **Giải thích được:** họ được chọn dự đoán được từ D1–D8 với độ chính xác leave-one-dataset-out ≥ 70 %, và phải hơn baseline "luôn chọn họ phổ biến nhất".
5. **Ổn định:** tỉ lệ họ trội ≥ 0.7 trên ≥ 80 % ô, dưới bootstrap calibration.

Phép so sánh chính cho Holm (họ F4): Δ R@1 và Δ NLL mức dataset giữa v2 (S3) và v1 (S1).

### B7. Thiết kế đánh giá: tách "phát triển" và "xác nhận"

- Bộ chọn v2 được thiết kế **sau khi đã thấy** các lỗi của v1 trên test (N8: rc CosPlace / MixVPR; N2; 4s3). Đây là thiết kế có tham chiếu test, giống A32, và phải công bố.
- Để có một claim sạch, cần một **tập xác nhận chưa từng nhìn**, khoá trước và chạy đúng một lần:
    - **Boreas:** 29 traversal, E18 mới dùng `boreas:8`. Các traversal còn lại (khoảng 20) có trong `boreas-vpr-dump` và chưa từng được đánh giá. Cần kiểm lại số traversal thực tế bằng loader;
    - **Oxford RobotCar raw:** các traversal chưa dùng;
    - **Time-warp seed mới** (4, 5) cho nord và nordseg1;
    - cmu-q2, cmu-q4 (chưa chạy).
- Các ô phát triển (đã nhìn) vẫn báo, nhưng gắn cờ "dev".
- Tập sàng lọc trước khi chạy cả đợt: khoảng 10 ô đại diện, mỗi nhóm G0–G4 có ≥ 1 ô, trong đó có các ô lỗi đã biết: rc CosPlace, rc MixVPR, 4s3 NetVLAD, msls-sf SALAD, nord-tw NetVLAD s1, cmu NetVLAD, oxford NetVLAD, nclt NetVLAD, kitti SALAD, qut-sb NetVLAD (ô canary).

### B8. Deliverable code và test (bổ sung danh sách v1.0)

- `hmmloc/select.py`: hàm thuần S1–S4 trên ma trận (không I/O).
- `hmmloc/exp/grids.py`: lưới chung.
- `hmmloc/exp/e38_selector.py`: chạy lưới một lần, lưu `calib_matrix.npz`, áp các bộ chọn, đánh giá test một lần cho mỗi cấu hình được chọn.
- Test:
    - IMM lồng fixed (B2);
    - S1 tái lập lựa chọn v1 trên 3 ô (so với registry);
    - stacking có trọng số trên simplex, tổng 1;
    - chặn truy cập test;
    - kết quả tất định với `HMMLOC_PAR` (trùng bit, giống E18).

---

## 4. Bổ sung Phase C — Benchmark và tái lập

- **C1+:**
    - pin môi trường (`requirements.txt`: numpy 2.x, scipy, scikit-learn, markdown; A40);
    - dry-run `plan.py` trên danh sách job E38 thật;
    - kiểm manifest runner có `build_commit` + `code_sha`, và **merge chép hai trường này vào registry** (A39).
- **C2+, canary mở rộng** (dừng ngay nếu có sai khác):
    - (a) 3 ô O1 của v1.0;
    - (b) **canary tất định**: `qut-sb netvlad`, kỳ vọng single 0.225, OURS 0.825 (run 20261128-256), phải trùng bit;
    - (c) 1 ô `nogit` tái chạy (A2-d);
    - (d) đo thật: thời gian khởi động phiên, RAM đỉnh mỗi job, độ trễ push. Cập nhật `costs.py` trước khi lập kế hoạch đợt lớn.
- **C3+:**
    - kế hoạch đợt sinh bởi planner, lưu `research/sched/plans/<ngày>_E38.json` (commit);
    - chi phí E38 xấp xỉ E18 v1 cộng họ IMM (khoảng +40 % lưới), vì cross-fit không chạy thêm HMM (B0-1);
    - **tính lại bằng planner**, không dùng số 39 phiên / 65 phút cũ;
    - bảng tách: 322 px / native, online / offline, **dev / xác nhận**.
- **C4+, schema registry v2** cho mọi run mới:
    - `config_hash` (sha256 của JSON chuẩn hoá lưới và lựa chọn);
    - `code_sha` (git tree hash của `hmmloc/`), `git_commit`, `build_commit`, `protocol_lock`;
    - `rss_peak_mb`, `wall_s`, `n_units`, `flags`;
    - `artifacts_manifest` (danh sách file + sha256), `log_path`.
    - **Cổng merge** `research/audit/validate_run.py`: từ chối hàng thiếu trường hoặc có metric không hữu hạn.
- **C5+, bảng bổ sung:**
    - regret của lựa chọn;
    - bản đồ chế độ (G0–G4 × họ được chọn);
    - ô mà v2 đổi lựa chọn so với v1, và kết quả;
    - reliability diagram;
    - chi phí;
    - **bảng xác nhận** (B7) tách riêng.

---

## 5. Bổ sung Phase D — Lan truyền bằng chứng hình học

**D0. Làm rõ yêu cầu dữ liệu.**

- I30 (k09: LightGlue + MAGSAC, inlier của ma trận cơ bản F) chỉ cần **cặp ảnh**, không cần mô hình 3D.
- Vì vậy MSLS-cph, 4Seasons và Oxford đều làm được I30 ngay.
- Chỉ phần 6DoF (M5, k11: PnP) cần 3D hoặc pose reference. Mục D2 của v1.0 ("khả năng xây dựng reference 3D") chỉ áp cho D5 (6DoF).

**D1+. Audit implementation** (đọc `e18_geofusion.py`):

1. Tách nhánh ứng viên (A43): output k09 hiện có tính trên tập hợp top-5 single ∪ top-5 HMM, nên **mọi nhánh của D3 tính được hậu kỳ**:
    - B = single+geo chỉ trên top-5 single;
    - D = HMM+geo chỉ trên top-5 HMM;
    - E = tập hợp (2K lời gọi matcher, tham chiếu trên);
    - cùng K, nên B và D có cùng số lời gọi matcher;
    - **không cần GPU** (74 904 cặp: CMU 60 668, RobotCar 14 236, trong `research/k09_out/`).
2. LLR hình học **có điều kiện** (A20 / I30.C):
    - g(x | s) = logit P(đúng | x, s) − logit P(đúng | s), với x = đặc trưng inlier, s = similarity ngoại quan;
    - fit trên ứng viên calibration;
    - so với g biên hiện tại.
    - Đo tương quan giữa s và số inlier trên calibration, để định lượng rủi ro đếm đôi.
3. Biên lưới w:
    - mở rộng {16, 32, 64, ∞}, với ∞ = **chặn cứng bằng hình học** (verification gating);
    - gắn cờ biên, mở rộng lưới một lần (R11);
    - nếu ∞ vẫn tốt nhất thì kết luận đúng là "hình học quyết định", và mô hình đúng là ràng buộc cứng, không phải emission mềm.
4. Tỉ lệ cặp suy biến (MAGSAC lỗi nên 0 inlier, A29) theo điều kiện, đặc biệt ban đêm. Nếu cao, g bị lệch ở đêm.

**D2+. Thứ tự:**

1. **CPU trên output sẵn có:** E44, E45, E46 (bên dưới), chỉ cần feature bank NetVLAD của rc / cmu.
2. **GPU sau đó:** k09 cho 4Seasons (3 tuyến) + Oxford + MSLS-cph trong **một phiên L4x4**.
    - Ước lượng: khoảng (2305 + 1716 + 2068 + 3381 + 4362) query × khoảng 10 ứng viên ≈ 138k cặp.
    - Thông lượng đã đo của k09 ≈ 74 904 cặp / 8.45 phút ≈ 8.9k cặp/phút, nên khoảng 16 phút cộng thời gian khởi động.
    - Tính lại bằng planner và cost model. Làm theo `CHIEN_LUOC_TOI_UU_GPU_L4x4.md`.
3. Sau đó chạy E34 v2 trên 5 dataset.

**D3+. Thiết kế lan truyền:**

- **Mẫu thưa (5 loại):**
    - đều 1/k với k ∈ {1, 2, 3, 5, 10};
    - Bernoulli p;
    - **theo cụm** (chỉ có hình học trong đoạn nhiều texture hoặc ban ngày);
    - **kích hoạt theo VoI** (I31): khi entropy posterior > θ hoặc margin top-1/top-2 < θ, với θ fit trên calibration để đạt ngân sách b % frame;
    - RobotCar (hình học mọi frame) cho mọi mẫu; CMU (1/3) cho 1/6, 1/9, 1/15.
- **Đường cong lan truyền:**
    - R@1 trên frame *không có* hình học, theo khoảng cách Δ đến frame có hình học gần nhất;
    - online: chỉ quá khứ; offline: hai phía;
    - fit half-life và so với L_eff của bộ lọc (H29).
- **Tiêm bằng chứng sai:**
    - thay g ở tỉ lệ ε frame có hình học bằng g của một ứng viên sai có nhiều inlier (đối kháng) hoặc ngẫu nhiên;
    - đo CW@0.9, độ dài chuỗi lỗi sau khi tiêm, thời gian phục hồi;
    - so g thô, g bị chặn (clipped / Huber) và g có điều kiện; có / không có leak (H31).
    - Đây là câu trả lời cho D3 câu 3 ("HMM có lan truyền nhầm không") và câu 4 (CW).

**D4+.** Nếu g có điều kiện làm w* rơi vào trong lưới, đó là bằng chứng A20 có thật và đã được sửa. Báo đánh đổi NLL / CW theo v1.0.

**D5+. Thêm metric:**

- số lời gọi matcher trên mỗi frame định vị đúng (chi phí);
- tách theo điều kiện (đêm);
- metric phần riêng cho "frame không có hình học" (v1.0 đã yêu cầu).

**D6+. Literature: danh sách cần xác minh trước khi claim** ([L], phải mở bài gốc):

- Bộ lọc chuỗi + hình học / 6DoF:
    - Stenborg et al., "Using Image Sequences for Long-Term Visual Localization", 3DV 2020;
    - Badino, Huber, Kanade, "Visual topometric localization", IV 2011;
    - Doan et al., ICCV 2019;
    - Xu, Sünderhauf, Milford, RA-L 2021;
    - Hansen & Browning, IROS 2014;
    - Hausler et al., MPF, RA-L 2019.
- Sequence đã học:
    - SeqNet (Garg & Milford, RA-L 2021);
    - Delta Descriptors (RA-L 2020);
    - SeqVLAD;
    - JIST;
    - CaseVPR.
- Hình học: HLoc (Sarlin et al., CVPR 2019); LightGlue (ICCV 2023).
- Gộp mô hình: stacking (Yao et al., Bayesian Analysis 2018); dynamic model averaging (Raftery, Kárný, Ettler, Technometrics 2010); IMM (Blom & Bar-Shalom, 1988).
- **Rủi ro novelty [H]:** "đưa hình học vào một bộ lọc rồi lan truyền theo thời gian" nhiều khả năng đã có trong các công trình topometric / particle filter (Stenborg 2020, Badino 2011).
    - Đóng góp bảo vệ được nhiều khả năng là: bằng chứng hình học **có hiệu chỉnh, có điều kiện (không đếm đôi), có ngân sách (VoI)**, trong một HMM hiệu chỉnh và có xét phụ thuộc, cộng phân tích định lượng sự lan truyền (half-life, ngưỡng độ thưa, độ bền với bằng chứng sai).
    - Không phải bản thân việc "hình học trong bộ lọc".

**D7+.** Ma trận claim–bằng chứng: xem §7 (khung cho `09_CLAIM_EVIDENCE_MATRIX.md`).

---

## 6. Nhánh nghiên cứu và thí nghiệm mở rộng (mới)

Điểm ưu tiên theo Ops Plan v1.3 §B.2 (0–3 cho mỗi tiêu chí):

- PB: khả năng phân biệt giả thuyết;
- QĐ: ảnh hưởng tới quyết định;
- TQ: tính tổng quát;
- KT: tính khả thi.

Chi phí dùng để phá hoà. **Tất cả là [H], chưa chạy.**

| E | Câu hỏi / giả thuyết | Thiết kế ngắn | Dữ liệu | Chi phí | PB/QĐ/TQ/KT | Phase | Quy tắc quyết định (đặt trước) |
|---|---|---|---|---|---|---|---|
| **E38** | **H24 (selector):** cross-fit + 1-SE + chặn non-inferiority (S3) giảm regret và giảm số ô thua ảnh đơn so với S1, NLL không xấu quá 2 % | B0–B3 | toàn bộ E18 + tập xác nhận B7 | Kaggle CPU, khoảng E18 v1 × 1.4 | 3/3/3/3 | B/C | ACCEPT nếu đạt B6 #1–#3; MODIFY nếu chỉ đạt #1 |
| **E39** | **H25 (BMA trong HMM):** LV+ME thêm mode "kernel rộng" (IMM, cùng emission) đạt ≥ max(fixed, LV+ME) − 0.005 trên ≥ 90 % ô. Nếu đúng thì không cần chọn cứng | S5; cùng lưới | như E38 | +1 họ trong E38 | 3/3/3/3 | B | ACCEPT thì thay bộ chọn cứng bằng một mô hình; REJECT thì giữ S3 |
| **E40** | **H26 (stacking):** linear-pool stacking ≥ họ được chọn bởi S3 về NLL test trên ≥ 2/3 dataset, R@1 non-inferior | S4 (trọng số từ calibration, tính trong run) | như E38 | gần 0 (hậu kỳ, trong run) | 2/2/3/3 | B | ACCEPT nếu đạt ở ≥ 2/3 nhóm chế độ |
| **E41** | **H27:** D1–D8 dự đoán được họ được chọn (LODO ≥ 70 %) và dấu của lợi ích HMM. **H2 / H28:** hình chữ U ngược hay hiệu ứng trần | mô hình hỗn hợp và cây quyết định nông trên current view | registry + D1–D8 (calibration) | phút, **chạy ngay được phần H2/H28** | 2/3/3/3 | A/C | trả lời trực tiếp C5 "dự đoán khi nào HMM có lợi" |
| **E42** | **H5, H6b:** ρ̂ dose-response; β_VIF so với β* (lưới β mịn) | A4 | nordseg1/2/5, cmu, cmu-q3/q6, 4s, nord | CPU nhỏ (khoảng 20 job) | 3/2/2/3 | A | H6b ACCEPT thì bỏ được lưới β (ρ̂ → β) và củng cố THEORY T1 |
| **E43** | **H10:** oracle 2×2 (I01) | A4 | nord-tw, 4s3, cmu, rc × 2 descriptor | CPU khoảng 8 job | 3/3/2/3 | A | chọn hướng đầu tư tiếp theo: emission (hình học, descriptor) hay transition |
| **E44** | **H29:** lan truyền hình học suy giảm theo khoảng cách với half-life ≈ L_eff; độ thưa 1/k với k ≤ 5 giữ ≥ 70 % lợi ích của hình học dày | D3+ (mẫu thưa, đường cong Δ), tách nhánh A43 | output k09 rc/cmu **có sẵn** | CPU, phút | 3/3/2/3 | D | ACCEPT thì claim "lan truyền" có định lượng |
| **E45** | **H30:** hình học kích hoạt theo VoI ở ≤ 50 % frame đạt R@1 của hình học mọi frame (vế thứ hai của H11, **chưa từng được kiểm**) | I31 | rc (mọi frame có hình học) | CPU, phút | 2/3/2/3 | D | ACCEPT thì có claim chi phí (cùng độ chính xác, ≤ 50 % lời gọi matcher) |
| **E46** | **H31:** g có điều kiện / bị chặn giảm ≥ 50 % CW@0.9 sau khi tiêm hình học sai, mất ≤ 0.005 R@1 | D1+-2, D3+ tiêm lỗi | rc, cmu | CPU, phút | 3/2/2/3 | D | ACCEPT thì A20 đóng, kèm bằng chứng |
| **E47** | **H32:** trạng thái vị trí liên tục (cạnh, độ lệch; node con) giảm ≥ 30 % lỗi near-miss (T4.1) | state (j, δ) rời rạc mịn hơn node; emission nội suy giữa r_j và r_{j+1} | cmu, rc | CPU vừa | 2/2/2/2 | C/D | bỏ nếu < 10 % hoặc chi phí > 3× |
| **E48** | **H33 (I08):** kernel theo arc-length mét bất biến mật độ bản đồ: lấy thưa map ×2, ×4 thì lợi ích HMM giữ trong ±0.01 và kernel được chọn không đổi theo mét | lấy thưa reference | cmu, 4s, boreas | CPU nhỏ | 2/1/3/3 | C | REJECT thì cần chuẩn hoá theo mật độ |
| **E49** | **H34:** kết luận chính lặp lại trên tập chưa từng nhìn (B7) | khoá PROTOCOL v2, chạy đúng 1 lần | Boreas traversal còn lại, Oxford traversal chưa dùng, time-warp seed 4/5 | Kaggle CPU | 3/3/3/2 | C | đây là bằng chứng [V] cho paper |
| **E50** | **H19 / I25:** off-map v2: lưới exit rộng hơn, re-entry, thời gian phục hồi, tiêm kidnap | null + exit (R11) | nclt, oxford, kitti, nord-holes | Kaggle CPU | 2/2/2/3 | C/D | ACCEPT nếu thời gian false-lock giảm ≥ 20 % ở cùng FPR |
| **E51** | **H9 / I06:** hubness / CSLS | A4 | cmu, rc, msls | CPU nhỏ | 2/1/2/3 | A/B | thêm vào emission nếu đạt |

Không đưa vào kế hoạch (lý do ghi để không lặp lại):

- VO đơn mắt (I16) và học CRF (I33): chi phí cao, chưa có bằng chứng nút thắt.
- Hình học bằng 3D foundation model (I34): chỉ sau E44–E46.
- CCBF (M4): parked, G3.

### Mẫu đặc tả (theo §4.1 v1.0): ví dụ điền sẵn cho E38 và E44

**E38**

| Trường | Nội dung |
|---|---|
| Experiment ID | E38 |
| Research question | Bộ chọn cross-fit có chặn non-inferiority có sửa được N8 (mất R@1 do fallback) và N2 (LV làm hại) mà không làm xấu hiệu chỉnh không? |
| Hypothesis | H24 (§6) |
| Motivation | N8, N2, A41; 05 §4 |
| Baseline | S1 (v1) trên cùng ma trận; single; fixed; SeqSLAM causal và SeqSLAM-calibrated |
| Independent variables | bộ chọn ∈ {S1, S2, S3, S4}, cùng lưới, cùng ứng viên M0–M7 |
| Dependent variables | R@1, NLL, ECE, CW@0.9, regret, độ ổn định lựa chọn |
| Control variables | descriptor, split, lưới (`grids.py`, hash), seed bootstrap, code_sha |
| Dataset / Descriptor | mọi ô E18 hiện hành (dev) + tập xác nhận B7 |
| Calibration protocol | fold theo sequence / traversal (B3-S2), chỉ calibration |
| Test protocol | 1 lần cho mỗi cấu hình được chọn; dev và xác nhận báo riêng |
| Metrics | B5; non-inferiority A3-c |
| Statistical test | bootstrap cụm hai tầng (A3-b); họ Holm F4; meta-analysis mức dataset |
| Expected findings | S3 ≥ S1 về R@1 ở các ô N8, ngang ở phần còn lại; NLL ≤ 1.02 × v1 |
| Failure criteria | B6 #1 hoặc #3 không đạt; tập xác nhận không lặp lại |
| Compute | Kaggle CPU; tính lại bằng planner sau canary (C2+) |
| Estimated runtime | xấp xỉ E18 v1 × 1.4 (lưới IMM); cross-fit không thêm lần chạy HMM |

**E44**

| Trường | Nội dung |
|---|---|
| Experiment ID | E44 |
| Research question | Bằng chứng hình học thưa lan truyền bao xa qua HMM, và mất bao nhiêu khi hình học thưa dần? |
| Hypothesis | H29 |
| Baseline | single, single+geo (top-5 single), HMM, HMM+geo (top-5 HMM); cùng K |
| Independent variables | mẫu thưa (1/k; Bernoulli p; cụm), Δ đến frame có hình học, online / offline |
| Dependent variables | R@1 trên frame không có hình học, theo Δ; NLL; CW@0.9 |
| Control variables | lưới HMM chọn trên calibration chỉ bằng ngoại quan (như E34); g fit trên calibration |
| Dataset | rc (hình học mọi frame), cmu (1/3) |
| Statistical test | bootstrap cụm (rc 134 sequence; cmu 86 sequence + slice) |
| Expected findings | half-life ≈ L_eff; 1/3 giữ phần lớn lợi ích |
| Failure criteria | gain trên frame không có hình học có CI chứa 0 ở mọi Δ ≥ 1 |
| Compute | CPU, phút, sau khi có feature bank NetVLAD rc/cmu |

---

## 7. Khung ma trận claim → bằng chứng → khoảng trống (cho `research/final/09_CLAIM_EVIDENCE_MATRIX.md`)

Trả lời 10 câu hỏi cuối của v1.0 §VII.

| # | Câu hỏi (v1.0 §VII) | Bằng chứng hiện có | Khoảng trống | Thí nghiệm đóng khoảng trống |
|---|---|---|---|---|
| 1 | HMM tốt hơn ảnh đơn khi nào? | P1, P7, F23, bản đồ chế độ 05 §2 [S] | claim theo ô, chưa theo dataset; CI few-cluster | A3-c/d, E41, E49 |
| 2 | Khi nào không có lợi? | N6 KITTI, N7 MSLS [S] | thiếu bộ dự báo trước | E41 (H27), E50 |
| 3 | Vận tốc ẩn có cần không? | F04, F16, F17, N2 [S] | chưa tách "quan sát tức thời" với "tính bền" | E38/E39 (H24a, H24b, H25) |
| 4 | IMM có giải quyết hạn chế của LV? | E18c 9 ô [S, chưa đưa vào bộ chọn] | lưới không đồng nhất (A41) | E38, E39 |
| 5 | IA có lợi độc lập không? | F11 (không, khi đứng một mình), F13 (có, ở tốc độ frame cao) [S] | thiếu liên hệ ρ̂ → β | E42 (H5, H6b) |
| 6 | Selector v2 có tổng quát hoá tốt hơn? | — | toàn bộ | E38, E40, E49 |
| 7 | Hình học có lan truyền qua HMM không? | F22: CMU 0.820 → 0.933 [S] | 2 dataset; chưa có đường cong theo Δ; A20 / A43 | E44, E45, E46 → GPU k09 mở rộng |
| 8 | Đóng góp nào thực sự mới? | NOVELTY.md: "chưa tìm thấy" sau 2 truy vấn | rà soát có hệ thống | D6+ |
| 9 | Hạn chế chưa giải quyết | 03 §B (10 mục) | thêm A37–A44 | Phase A |
| 10 | Hướng giá trị nhất tiếp theo | 05 §6 | — | xếp hạng §6 file này |

---

## 8. Lịch thực thi tích hợp (theo phụ thuộc, không theo ngày)

| Sprint | Việc | Cần gì | Chạy ở đâu |
|---|---|---|---|
| **0 (chạy ngay)** | A2-a current view + overlay + `test_registry.py`; A2-b chuẩn JSON; A1+ `check_findings.py`; A3: bảng đơn vị suy luận + **code** thống kê mới (bootstrap cụm hai tầng, non-inferiority, meta-analysis, p bootstrap) kèm test trên dữ liệu tổng hợp; A3-g `blockstats` trong `Bench.evaluate`; E41 phần H2/H28 trên điểm ước lượng; A39 schema v2 + `validate_run.py`; A5 tài liệu | không cần token hay feature bank | container này (local, < 10 phút mỗi việc) |
| **1a** | **Đợt "chỉ đánh giá"** (A45): chạy lại phần test của các ô hiện hành với cấu hình đã lưu trong `sel`, chỉ để sinh `blockstats`. Sau đó đếm lại non-inferiority, meta-analysis và Holm theo A3 | feature bank + Sprint 0 | Kaggle CPU (rẻ hơn E18 nhiều: không tìm lưới) |
| 1 | A2-c A24 + bộ đếm A42; A2-d provenance (tái chạy mẫu); E42; E43; E51; code selector v2 (`select.py`, `grids.py`, `e38_selector.py`) + test; E44–E46 trên output k09 sẵn có. **Có thể chạy sớm, song song:** canary O1 (3 ô msls-cph DINOv2 / MixVPR, nclt DINOv2; = task 1 của `handoff/PDF3_Handoff.md` §8). Nó không phụ thuộc Phase B, vừa sửa 3 ô cũ vừa đo khởi động / RAM thật cho `costs.py` | **feature bank**: token Kaggle + `handoff/Process/fetch_feature_bank.py` (khoảng 19 GB, đã kiểm trùng bit). Lưu ý: dump video-rate `hmm-k01-nordseg` mà A24 cần nằm ngoài installer, phải tải bằng `kag.sh … kernels output` | local (job ngắn), Kaggle CPU cho job > 10 phút (R5) |
| 2 | **Khoá PROTOCOL v2** (`protocol_lock.json`, DECISIONS) → canary C2+ → đợt E38/E39/E40 (dev) | Sprint 1 xong; người dùng duyệt quy mô đợt | Kaggle CPU theo D16, `plan.py` → `orchestrate.py` |
| 3 | Phân tích Phase C; **E49 tập xác nhận** (chạy 1 lần); E47, E48, E50 | Sprint 2 | Kaggle CPU |
| 4 | GPU: một phiên L4x4 cho k09 (4s × 3, Oxford, MSLS-cph) → E34 v2 trên 5 dataset; M5 / 6DoF cho 4s; D6 literature; D7 paper outline; `research/final/` | Sprint 1 (E44–E46) phải xong để thiết kế khoá trước | 5 tài khoản GPU (D13/D16) |

Đối chiếu với 3 task của bàn giao 29/11 (`handoff/PDF3_Handoff.md` §8):

- task 1 (đợt CPU nhỏ O1) = canary, đưa lên Sprint 1;
- task 2 (khoá PROTOCOL v2 + IMM+ME, đợt E18 + E37 v2) = Phase B + Sprint 2, nhưng **sau** Phase A theo v1.0;
- task 3 (smoke L4, k09 mở rộng) = Sprint 4, **sau** E44–E46 trên CPU.

Quy tắc giữ từ v1.0, nhắc lại vì có rủi ro vi phạm cao:

- Không chạy Sprint 2 trước khi PROTOCOL v2 khoá.
- Không dùng GPU khi E44–E46 (CPU) chưa trả lời được câu hỏi.
- Mọi job > 10 phút đẩy lên Kaggle CPU.
- Chi phí lấy từ planner sau canary.

---

## 9. Quyết định cần người dùng duyệt (chỉ những gì agent không tự quyết được)

1. **Token Kaggle** (`accounts.tsv`, đặt trong scratchpad) cho phiên thực thi. Từ Sprint 1 trở đi bắt buộc, vì container không có feature bank (khoảng 19 GB).
2. **Tập xác nhận chưa từng nhìn** (B7): đồng ý dành các traversal Boreas / Oxford chưa dùng và time-warp seed 4/5 làm test xác nhận, khoá trước, chạy một lần.
3. **Quy mô đợt E38** sau canary. Theo D16: ít tài khoản và phiên nhất. Planner sẽ đưa số phiên và phút cụ thể.
4. **GPU:** một phiên L4x4 cho k09 mở rộng (Sprint 4), trên 5 tài khoản GPU.
5. **Hướng claim chính** (05 §7): VPR có xác suất + phân tích chế độ, hay hệ robotics 6DoF. Lựa chọn này ảnh hưởng thứ tự Sprint 3–4.

## 10. Rủi ro bổ sung và cách chặn

| Rủi ro | Chặn bằng |
|---|---|
| Thiết kế v2 có tham chiếu test (N8 đã biết) nên bị cáo buộc overfit | tập xác nhận chưa nhìn (B7, E49); công bố như A32 |
| Nhiều bộ chọn S1–S5 tạo "khu vườn rẽ nhánh" | **S3 là chính**, đăng ký trước; các bộ khác là độ nhạy |
| Đếm ô thay cho đếm dataset | A3-d meta-analysis; báo khoảng dự báo |
| CI vô nghĩa ở dataset ít traversal | quy tắc A3-a, khối con A3-b |
| Reset âm thầm che lỗi dữ liệu (A42) | bộ đếm guard trong output, cổng merge từ chối nếu > 0 mà chưa có giải thích |
| Bảng lấy nhầm run (A37) | current view + test registry |
| Tiêu tốn GPU khi câu hỏi trả lời được bằng CPU | thứ tự D2+ |
| Claim novelty "hình học trong bộ lọc" | D6+: đặt claim vào hiệu chỉnh / điều kiện / ngân sách / phân tích lan truyền |

---
*Nguồn số liệu ở §1:*

- *`research/registry/runs.jsonl` (HEAD `6887d09`);*
- *`research/runs/*/metrics.json` (run E18 hiện hành theo quy tắc "dòng ok cuối"), dùng cho số sequence test và phân bố lựa chọn;*
- *`research/k09_out/*.json` (đếm cặp);*
- *code `hmmloc/hmm.py`, `hmmloc/exp/{bench,e07_motionev,e15_vmodels,e18_geofusion}.py`, `research/make_tables.py`, `research/handoff_v4/make_all_results.py`.*

*Lệnh kiểm môi trường: `python3 tests/test_hmm_core.py` (PASS 4/4 sau khi cài scipy / scikit-learn), `python3 research/sched/test_sched.py` (PASS).*
