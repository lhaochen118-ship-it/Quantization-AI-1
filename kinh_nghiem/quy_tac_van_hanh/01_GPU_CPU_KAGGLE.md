# Quy tắc vận hành Kaggle: GPU, CPU, tài khoản

> **Bản GỘP cho repo mới Quantization-AI-1 (11/12/2026).** Nguồn: `quy_tac_van_hanh/01_GPU_CPU_KAGGLE.md` của repo cũ — bản mới nhất giống hệt nhau ở nhánh `17`, `claude/adoring-knuth-kq9at3`, `claude/focused-sagan-wln53f` (blob `e12a2a1`); bản cũ hơn ở `gpu-tier-quant` (blob `721f5b9`). Mục 0 bên dưới là tóm tắt **quy tắc hiện hành mới nhất** (gồm cả các bài học vận hành 11/12 chỉ có trong `experience_faults/`, nhánh `17` và `claude/adoring-knuth-kq9at3`); mục 1–7 là nguyên văn bản mới nhất; mục 8 là lịch sử cập nhật. Tên tài khoản đã ẩn danh (`accNN`, `kNN`, `tNN`); bảng ánh xạ tên thật KHÔNG nằm trong repo.
> Khi áp dụng cho dự án mới: tên tài khoản, đường dẫn (`experiments/qlab/...`), biến `QLAB_*` là của repo cũ — giữ nguyên tắc, đổi tên cho hợp code mới (tham khảo `../code_tham_khao/`).

## 0. Quy tắc hiện hành — mới nhất trước (tóm tắt có dẫn ID)

**0.0 Tầng GPU và hàng đợi (lần 5, 13/12/2026, chủ dự án) — THAY THẾ các mục 0.1 về thời gian chờ và số lần chuyển tài khoản:**
- Tài khoản có **L4 ×4** thì **ưu tiên dùng L4 ×4**. Metadata: `machine_shape: "NvidiaL4"` + `competition_sources: ["gemma-4-developer-agent"]` + `enable_internet: false` (tên `NvidiaL4X4` không tồn tại; HMM-OPS-01). Probe 13/12 11:5xZ: k14–k18 đã tham gia cuộc thi L4, k03–k13 chưa. Danh sách nằm trong `QTRI_L4` (`ops/start_qtri.sh`).
- Code phải **tận dụng cả 4 GPU / 96 GB**:
  - Mỗi GPU chạy một tiến trình độc lập (HMM-OPS-48).
  - Phần chung chạy một lần (HMM-OPS-50); sau đó các worker nhận việc qua hàng đợi file `os.rename` theo LPT (HMM-OPS-49).
  - Worker khởi động trước, để thời gian nạp model chồng lên phần chung.
  - Mỗi worker có `OMP_NUM_THREADS = số CPU / số worker` (Q20) và `BS_CACHE` riêng.
  - Kết quả được gộp theo đúng thứ tự chạy tuần tự. Test bắt buộc: chạy 1 worker và nhiều worker phải ra kết quả byte-identical.
  - Đã áp dụng cho CSGC A2 (`csgc/a2.py`, tách cả bước static calibration theo tài liệu) và AKV K17 (`akv/nodes3.py::_doc_parallel`).
- Tài khoản không có L4 ×4 thì dùng **RTX PRO 6000** (`NvidiaRtxPro6000` + `generalist-gaming-agent`).
- **Hàng đợi:**
  - QUEUED quá **20 phút (L4 ×4)** hoặc **40 phút (RTX)** thì huỷ (chỉ khi chắc chắn đang QUEUED) → kiểm tra code → đẩy lại **trên chính tài khoản đó** (`sticky`).
  - Sau **3 lần** như vậy thì đổi sang tài khoản khác.
  - **Đẩy lỗi 3 lần** trên một tài khoản thì đổi sang tài khoản khác. Lỗi "Maximum batch GPU session" không tính là một lần.
- **Guard tầng trong kernel:** bootstrap kiểm `nvidia-smi`.
  - L4 phải có đủ 4 GPU "L4"; RTX phải là "RTX PRO 6000".
  - Sai tầng thì in `QTRI_NO_GPU wrong tier` và thoát mã 3 để job được xếp lại, không chạy chậm trên máy sai.
  - Hai lần NO_GPU trên một tài khoản → tài khoản đó không được giao GPU trong 2 giờ.
  - 13/12: k16 xin L4 nhưng bị Kaggle âm thầm cấp T4 ×2, và guard đã chặn đúng.
- Trước khi chạy: test unit của track phải pass (release từ chối nếu fail), và test bootstrap sinh ra phải chạy được end-to-end trên CPU với `nvidia-smi` giả.
- Kernel in `QTRI_GPU_UTIL gpuN:mean…%/peak…GB`, lấy mẫu `nvidia-smi` mỗi 30 s (HMM-OPS-57), để chứng minh cả 4 GPU đều làm việc.

**0.1 Hàng đợi và vòng GPU (lần 4, 11/12/2026, chủ dự án):**
- RTX PRO 6000: metadata `machine_shape: "NvidiaRtxPro6000"` + `competition_sources: ["generalist-gaming-agent"]` + `enable_internet: false` + `enable_gpu: true` (QL-A17, QL-A18, QL-A20, HMM-OPS-02/04). Sai tên shape → Kaggle âm thầm cấp T4/CPU: luôn kiểm `nvidia-smi` trong log (guard GPU là bước đầu của mọi kernel GPU).
- Job nằm QUEUED quá **35 phút** → huỷ (**chỉ khi status xác nhận QUEUED**; không huỷ RUNNING hoặc trạng thái không rõ/429, QL-B10) → kiểm tra TOÀN BỘ code → sửa triệt để (cả file anh em, QL-A41) → release xanh → đẩy lại.
- 5 lần không được trên một tài khoản → chuyển job sang **tài khoản khác** (`avoid_acc`, `MOVE-ACC`). **Không dùng L4** (chỉ bật lại khi chủ dự án cho phép).
- Slot trống (kernel COMPLETE/ERROR) → đẩy job mới **ngay** (≤ 1 vòng poll 30 s); plan đợt sau phải sẵn trước khi đợt hiện tại cạn (QL-A57, QL-G-V16-3). Job đợt N đạt gate → đẩy ngay job đợt N+1 tương ứng (T10).

**0.2 Làn theo loại tài khoản (11/12, QR-A01, QR-A04, QL-A62, QL-A51):**
- Tài khoản RTX chỉ nhận job RTX. Job T4/CPU chỉ giao cho tài khoản **đã chứng minh** chạy được loại máy đó (vd tài khoản T4-only). Trên tài khoản RTX, job T4 từng QUEUED 3,5 h và job CPU QUEUED > 1,5 h, chiếm slot.
- Trước khi đẩy hàng loạt lên nhóm tài khoản chưa dùng trong phiên: đẩy 1 probe 1 dòng cho mỗi loại máy (CPU/T4/RTX); chỉ mở làn khi probe RUNNING/COMPLETE trong 10 phút. Job CPU QUEUED > 30 phút trên tài khoản chưa chứng minh → huỷ (khi chắc QUEUED) và đổi tài khoản.
- Tài khoản mới / vừa accept luật cuộc thi: kiểm quyền RTX trước khi chọn giữ tài khoản; `kernels pull -m` phải cho `docker_image` loại `private-byod` và `keywords: ["gpu"]` (image CPU `gcr.io/kaggle-images/python` = Kaggle bỏ qua yêu cầu RTX). NO_GPU 2 lần → `TIER-COOL` cặp (tài khoản, loại máy) 2 h; trước khi cấm tài khoản ở RTX, hỏi trạng thái verify + accept luật.
- Mỗi tài khoản **2 phiên GPU + 5 phiên CPU** cùng lúc; lấp đầy tài khoản này rồi mới sang tài khoản kế (T6, T7). Đồng bộ bộ đếm slot bằng `kernels list --mine` lúc khởi động và sau mỗi PUSHFAIL vì slot; PUSHFAIL vì slot không tính là một lần thử (QL-A59). Tài khoản cần bỏ: đưa vào `retired`, không gỡ token khi còn kernel (QL-A50).

**0.3 API, offline, bộ nhớ:**
- Gọi API Kaggle cách nhau ≥ 1,5 s qua một cổng chung; 429 → mọi luồng nghỉ 90 s, thử lại ≤ 3 lần, không đánh lỗi job; cache quota tốt gần nhất, 429 không bao giờ đưa quota về 0 (QL-A49, HMM-OPS-12/13/32). Rate-limit `kernels status` → không gọi status 15 phút (QL-B10).
- RTX không có internet: mọi model/data của plan phải có offline (dataset hoặc kernel tài sản) trước khi đẩy; kiểm `offline_ok`/`find_asset` ngay khi sinh plan (QL-A54, QR-A03). Môi trường launcher phải cho phép host HF và `www.kaggleusercontent.com` (tải output) (QR-A02, QR-A03). Dataset nhiều thư mục: `--dir-mode zip`; không nén `.gz` (QL-A24).
- Job dự phòng sang T4 chỉ khi `t4_ok` và bộ nhớ đỉnh (model + activation + logits[T, vocab] fp32) < 14 GB; NLL tính theo đoạn (QR-G02, QL-A53). Job CPU: ước RAM đỉnh với model **lớn nhất** trong plan (< 30 GB CPU Kaggle) (QL-A65).

**0.4 Orchestrator, container, check-in:**
- Container của phiên Claude bị thu hồi khi chat rảnh: orchestrator chỉ sống trong lúc có lượt. Việc ĐẦU TIÊN mỗi lượt: kiểm tiến trình orchestrator, chết thì khởi động lại (script từ chối chạy khi 0 tài khoản), bật lại cả vòng auto-commit; check-in ≤ 15–30 phút khi còn job chạy và slot trống; muốn chạy liên tục thì đặt orchestrator ở môi trường bền (QL-A57, QL-B13, HMM-OPS-93).
- Không `sleep`/poll trong turn; dùng lịch đánh thức (`send_later`) theo thời gian job thật (QL-A60, QL-B9, VQ-3). Không kiểm tra dày đặc làm phiền chủ dự án (T8).
- Chỉ thêm job dùng loại job mới vào plan **sau khi** release chứa code đó đã xanh (QL-A61). Một job NEEDS_FIX CODE → giữ mọi job anh em chưa chạy (QL-A58).
- Phân loại lỗi: hạ tầng (kẹt hàng đợi, NO_GPU, bị huỷ, 429) → đẩy lại; CODE (traceback sau `GPU_OK`) → dừng chờ sửa; OOM → dừng chờ người xem. Không bao giờ tự đẩy lại y nguyên một lỗi xác định (QL-A20, QL-A27, HMM-CORE-4). Kernel COMPLETE ≠ job thành công: kiểm marker/output (HMM-OPS-11).

**0.5 Bảo mật và ẩn danh:**
- Token Kaggle/HF không bao giờ ghi vào file, repo hay memory; chỉ qua biến môi trường của từng lệnh.
- Repo public: tên tài khoản trong log/kết quả tải về phải ẩn danh `accNN` trước khi commit. Thứ tự: ẩn danh → `git add` → quét tên thật + token trên phần **staged** → có kết quả thì `git reset` và dừng. Chỉ commit thư mục kết quả đã xong (QL-A31, QL-A55, QL-A68, QL-A69, NEW-20261210-1).

---

> **Bắt buộc.** Cập nhật 10/12/2026 (lần 2, 16:35 UTC) theo yêu cầu của chủ dự án: RTX chờ quá **35 phút** thì huỷ, kiểm tra code (có lỗi thì sửa triệt để) rồi mới đẩy lại; 5 lần không được thì fallback L4 ×4. Thay thế quy tắc "15 phút" và quy tắc cũ "RTX ×3 → L4 ×3 → T4, huỷ sau 10 phút".
> **Cập nhật lần 3 (10/12/2026 16:40 UTC): KHÔNG dùng L4.** Mọi tài khoản (kể cả tài khoản còn ít quota) đều chạy được RTX. Hết 5 lần RTX → kiểm tra code → vòng RTX mới; vòng L4 bên dưới chỉ còn để tham khảo (bật lại bằng `QLAB_USE_L4=1` khi chủ dự án cho phép).
> Bộ điều phối `experiments/qlab/orchestrate.py` đã cài đặt quy tắc này và có test riêng (`experiments/qlab/test_orchestrate_policy.py`).
> Quy tắc tiết kiệm token và giờ máy nằm ở [`../quy_tac_toi_uu/`](../quy_tac_toi_uu/README.md).

> **Cập nhật lần 4 (11/12/2026, chủ dự án) — QUY TẮC HIỆN HÀNH, thay mục 1 bên dưới khi mâu thuẫn:**
> 1. Job nằm hàng đợi RTX PRO 6000 quá **35 phút** → huỷ (chỉ khi chắc chắn QUEUED).
> 2. **Kiểm tra TOÀN BỘ code** của job (compile, metadata, test release, log lần trước). Có lỗi → **sửa triệt để** (cả script anh em, QL-A41), release lại cho test xanh.
> 3. Đẩy lại. Lặp vòng 1→3.
> 4. **Sau 5 lần trên một tài khoản vẫn không chạy được → đẩy job sang tài khoản KHÁC** (orchestrator: `avoid_acc`, sự kiện `MOVE-ACC`; chỉ quay lại tài khoản đã tránh khi mọi tài khoản đều đã bị tránh). Không dùng L4.
> 5. **Hết một phiên (kernel COMPLETE/ERROR, slot trống) → đẩy job mới vào ngay** (≤ 1 vòng POLL = 30 s). Không bao giờ chờ cả đợt xong mới đẩy; plan đợt sau phải sẵn trước khi đợt hiện tại cạn (xem QL-A57).

## 1. Vòng lặp xin GPU (mọi job GPU, trừ job chạy được trên T4 ×2, xem mục 3)

```
VÒNG RTX  (RTX PRO 6000, machine_shape NvidiaRtxPro6000 + competition_sources ["generalist-gaming-agent"])
  đẩy job → sau 35 phút vẫn QUEUED → huỷ (kernels delete) → KIỂM TRA CODE (mục 2; có lỗi → NEEDS_FIX,
  sửa triệt để, release lại) → đẩy lại
  lặp tối đa 5 lần
  hết 5 lần mà chưa chạy được → kiểm tra code lần nữa → fallback VÒNG L4 ×4
VÒNG L4   (L4 ×4, machine_shape NvidiaL4 + competition_sources ["gemma-4-developer-agent"])
  đẩy job → sau 15 phút vẫn QUEUED → huỷ → đẩy lại
  lặp tối đa 5 lần
  hết 5 lần → quay lại VÒNG RTX
```

- **Một lần "không được"** là một trong hai trường hợp: kernel vẫn ở trạng thái QUEUED sau 35 phút (RTX) / 15 phút (L4), hoặc guard GPU trong kernel in `NO_GPU`, nghĩa là Kaggle cấp máy không có GPU.
- **Không tính là một lần thử:**
  - lỗi "Maximum batch GPU session count": tài khoản nghỉ 5 phút, job chuyển sang tài khoản khác;
  - lỗi "must accept this competition's rules": loại cặp (tài khoản, tầng) vĩnh viễn;
  - lỗi hết quota tuần.
- **Không tự rơi xuống T4.** Job lớn cứ lặp giữa RTX và L4. T4 chỉ dành cho job được đánh dấu chạy được trên T4 (mục 3).
- **Job ghim tầng:**
  - `rtx_only` (ví dụ model 8B): từ 10/12 lần 2 **cũng fallback sang L4 ×4** sau 5 lần RTX (quy tắc chủ dự án). L4 24 GB/GPU làm đổi ctx của Fisher, nhưng mọi biến thể trong cùng job dùng chung Fisher nên so sánh trong job vẫn hợp lệ. Số liệu tái lập chéo phần cứng (E00) phải ghi phần cứng.
  - `l4_only`: chỉ lặp vòng L4.
- **Chỉ huỷ khi chắc chắn trạng thái là QUEUED.** Không bao giờ huỷ job đã RUNNING hoặc job có trạng thái chưa rõ, ví dụ khi bị rate-limit (QL-B10).
- **Lưu ý (QL-A30):** khi hàng đợi RTX nghẽn, từng đo được 10–32 phút từ lúc đẩy tới output đầu tiên. Huỷ ở phút 15 làm mất vị trí trong hàng. Chủ dự án đã chọn ngưỡng 35 phút cho RTX (`QLAB_QUEUE_TIMEOUT_RTX` = 2100) và giữ 15 phút cho L4 (`QLAB_QUEUE_TIMEOUT`).
- **Không có tài khoản nào chạy được L4** (thiếu luật cuộc thi hoặc thiếu quota cho job): job quay lại vòng RTX ngay (`L4-INFEASIBLE`), không nằm chờ.

## 2. Kiểm tra code sau 5 lần RTX thất bại

**Phần tự động** (hàm `code_check` trong orchestrator). Nếu sai, job chuyển sang `NEEDS_FIX` và không đẩy nữa:
- file release (`qlab.py`, `jobs.py`) biên dịch được;
- `job.py` dựng cho tầng RTX và L4 là Python hợp lệ;
- metadata đúng: `machine_shape` chính xác (không dùng `NvidiaL4X4`, QL-A17), `competition_sources` đúng grant của tầng (QL-A18), `enable_internet: false` (kernel có grant mà bật internet bị lỗi 400, QL-A20), `enable_gpu: true`.

**Phần agent làm bằng tay** khi thấy sự kiện `CODECHECK` trong `events.log`:
1. Đọc log của các lần thử, nếu có. Traceback xuất hiện sau `GPU_OK` là lỗi code, không phải lỗi hạ tầng.
2. Kiểm tra tài sản offline: model và dữ liệu đã có trong dataset hoặc kernel tài sản chưa (QL-A21, QL-A24, file `.gz` bị Kaggle tự giải nén).
3. Kiểm tra quy tắc tài khoản (`account_rules.json`), quyền dự cuộc thi (`userHasEntered`, QL-A19) và quota GPU còn lại.
4. So với một cấu hình đã chạy được gần nhất (ledger hoặc job DONE). Tìm cấu hình chạy được trước, rồi mới giả thuyết về nền tảng (QL-A17, QL-A18).
5. Sửa xong thì ra release mới (`release.py`). Orchestrator tự đưa job `NEEDS_FIX` lỗi CODE về hàng đợi khi release đổi.

## 3. T4 ×2 và hai tài khoản chỉ có T4

- **Chỉ có 2 tài khoản `acc67` và `acc60` là chỉ có T4 ×2.** Không đẩy job RTX/L4 lên hai tài khoản này.
- Job chạy được trên T4 ×2 và không cần GPU lớn thì **ưu tiên giao cho hai tài khoản này trước**, để các tài khoản có RTX/L4 rảnh cho job lớn. Trong `plan.json`, đánh dấu job đó `t4_ok: true`. Orchestrator sẽ đẩy nó lên T4 của tài khoản T4-only nếu còn slot, nếu không thì cho vào vòng RTX/L4 như bình thường.
- **Tiêu chí `t4_ok`** (phải thoả cả 4):
  - mỗi GPU ≤ 16 GB VRAM, có tính cả đỉnh của pha tốn bộ nhớ nhất (QL-A2, QL-A10, QL-A11);
  - chạy đúng ở fp16, vì T4 không có bf16. Model từ 4B trở lên có tiền sử tràn số fp16 (QL-A22, QL-A26), nên mặc định không `t4_ok`;
  - ước lượng thời gian dưới 12 giờ, đã tính pha đắt nhất nhân số worker (QL-A20);
  - không cần so sánh cùng dtype với ô đã chạy trên RTX/L4 (QL-A28).
- Job cần internet (model chưa có trong tài sản offline) chỉ chạy được trên T4, nên cũng đi vào các tài khoản T4-only trước.
- Danh sách tài khoản T4-only nằm trong `$QLAB_WORK/account_rules.json` (`{"t4_only": ["acc67", "acc60"], "no_l4": [...]}`), file này để **ngoài repo** (QL-A31). Thiếu file thì orchestrator dừng.

## 4. Slot mỗi tài khoản và thứ tự lấp đầy

- **Mỗi tài khoản chạy cùng lúc tối đa 2 phiên GPU và 5 phiên CPU.** 40 tài khoản cho tổng 80 phiên GPU và 200 phiên CPU. Nguồn này miễn phí, phải tận dụng hết.
- **Lấp đầy một tài khoản trước, hết slot mới sang tài khoản tiếp theo**, theo thứ tự trong file tài khoản. Orchestrator mặc định `QLAB_MAX_GPU_PER_ACC=2`, `QLAB_MAX_CPU_PER_ACC=5`.
- Trước khi giao job GPU lớn, kiểm tra quota tuần (30 h, `kaggle quota`). RTX/L4 cũng trừ quota tuần.

## 5. CPU: đẩy hết lên Kaggle

- Mọi tác vụ tốn CPU (encode, PTQ trên CPU, đánh giá, tính GT, phân tích nặng) chạy trên **phiên CPU Kaggle**: 4 vCPU, 32 GB RAM, có internet.
- CPU của container Claude chỉ dùng cho việc bắt buộc phải chạy ở đó: điều phối, git, test nhanh, gộp và phân tích kết quả nhỏ (dưới vài phút), dựng kernel. Job dài hơn 10 phút không chạy cục bộ, vì container có thể khởi động lại (QL-B13).
- Trong mỗi phiên CPU Kaggle, song song theo công thức làn × ipar = 4 vCPU (HMM). Chạy smoke test từng cái một (QL-B5).

## 6. Dữ liệu và kết quả dùng chung

- Mọi dataset và kết quả có thể tái sử dụng (vector đã encode, GT, token đã tokenize, model offline, wheel, kết quả trung gian) phải lưu thành **Kaggle dataset public trên `acc66`**. Nếu tài khoản này bận thì lưu sang **`acc99`**. Các tài khoản khác chỉ việc gắn dataset vào (`dataset_sources`), không tải hay tính lại.
- Model có giấy phép hạn chế (Llama, Qwen2.5…) không đăng public được: giữ trong kernel tài sản private của từng tài khoản (QL-A21).
- Danh sách dataset hiện có: ghi ở `experiments/qlab_docs/HANDOFF.md`.

## 7. Các quy tắc cũ vẫn giữ nguyên

- **Guard GPU là bước đầu tiên của mọi kernel GPU.** Gặp `NO_GPU` thì đẩy lại. Trên T4, tài khoản nào gặp 2 lần thì cấm dùng GPU ở tài khoản đó.
- **Phân loại lỗi:**
  - hạ tầng (kẹt hàng đợi, NO_GPU, bị huỷ từ ngoài): đẩy lại;
  - CODE (traceback): dừng, chờ sửa;
  - OOM: dừng, chờ người xem.
  Không để orchestrator tự đẩy lại y nguyên một lỗi xác định (QL-A20, QL-A27).
- **Gọi API Kaggle cách nhau ít nhất 1.5 s.** Gặp rate-limit thì không gọi endpoint status trong 15 phút (QL-B10).
- **Ngưỡng treo khi RUNNING** = median thời gian đo được của cùng họ job trên cùng tầng × 2 (QL-A25).
- **Token Kaggle không bao giờ ghi ra file, repo hay memory.** Chỉ truyền qua biến môi trường cho từng lệnh.
- **Repo này đang public:** không commit token. Tên tài khoản trong log hoặc kết quả tải về thì ẩn danh thành `accNN` (QL-A31).
- **Vòng lặp nền chết khi turn của Claude kết thúc.** Dùng lịch đánh thức (`send_later`) để theo dõi, không `sleep` hay poll trong turn.

## 8. Lịch sử cập nhật (cũ → mới)

| Lần | Thời điểm | Nội dung | Nguồn |
|---|---|---|---|
| 0 | trước 10/12/2026 | "RTX ×3 → L4 ×3 → T4, huỷ sau 10 phút" | nhắc lại trong preamble các bản sau |
| 1 | 10/12/2026 (commit `b84a90d`, `d5c1cee`) | RTX 5 lần × **15 phút** → kiểm tra code → (L4 5 lần × 15 phút → quay lại RTX); `rtx_only` chỉ lặp RTX; ngưỡng đổi bằng `QLAB_QUEUE_TIMEOUT`. Bản `b84a90d` còn dòng "các bộ đẩy job khác (`direction_c/launch.py`, `vector_search/kaggle/`) gán tài khoản bằng tay → người đẩy job phải tự làm đúng quy tắc" | nhánh `gpu-tier-quant` (blob `721f5b9`); `CLAUDE.md` các nhánh tóm tắt: "RTX 5 lần × 15 phút → kiểm tra code → L4 5 lần × 15 phút → quay lại RTX" |
| 2 | 10/12/2026 16:35 UTC (commit `d821ca1`) | RTX chờ quá **35 phút** thì huỷ; kiểm tra code sau mỗi lần huỷ; 5 lần → fallback L4 ×4; `rtx_only` cũng fallback L4; job không chạy được L4 quay lại RTX (`L4-INFEASIBLE`) | nhánh `17` |
| 3 | 10/12/2026 16:40 UTC (commit `e7f54ae`) | **Không dùng L4**; hết 5 lần RTX → kiểm tra code → vòng RTX mới (`QLAB_USE_L4=1` để bật lại) | nhánh `17` |
| 4 | 11/12/2026 02:21 UTC (commit `23ae085`) | 5 lần không được trên một tài khoản → **tài khoản khác** (`avoid_acc`/`MOVE-ACC`); hết phiên → đẩy job mới ngay | nhánh `17` = `claude/adoring-knuth-kq9at3` = `claude/focused-sagan-wln53f` |
| 4b | 11/12/2026 11:52 UTC (commit `a89773d`) | T8–T10: thời gian chủ dự án là quan trọng nhất; CPU Kaggle song song GPU Kaggle; không chờ hết đợt | nhánh `17` (`quy_tac_toi_uu/README.md`, `CLAUDE.md`) |
| 5 | 11/12/2026 (V17, V17.5/V17.6) | Làn theo loại tài khoản + probe trước khi đẩy hàng loạt (QR-A01, QR-A04); kiểm `docker_image` khi tài khoản mới accept luật (QL-A51 bổ sung V17); host tải output/HF (QR-A02, QR-A03) | `experience_faults/` nhánh `17`, `claude/adoring-knuth-kq9at3` (tóm tắt ở mục 0) |

**Nguyên văn các dòng của bản lần 1 (nhánh `gpu-tier-quant`) đã bị thay thế:**
```
> **Bắt buộc.** Cập nhật 10/12/2026 theo yêu cầu của chủ dự án. Thay thế quy tắc cũ "RTX ×3 → L4 ×3 → T4, huỷ sau 10 phút".
  đẩy job → sau 15 phút vẫn QUEUED → huỷ (kernels delete) → đẩy lại
  hết 5 lần mà chưa chạy được → KIỂM TRA CODE (mục 2)
- **Một lần "không được"** là một trong hai trường hợp: kernel vẫn ở trạng thái QUEUED sau 15 phút, hoặc guard GPU trong kernel in `NO_GPU`, nghĩa là Kaggle cấp máy không có GPU.
  - `rtx_only` (ví dụ model 8B: L4 24 GB làm đổi ctx của Fisher): chỉ lặp vòng RTX, vẫn kiểm tra code sau mỗi 5 lần.
- **Lưu ý (QL-A30):** khi hàng đợi RTX nghẽn, từng đo được 10–32 phút từ lúc đẩy tới output đầu tiên. Huỷ ở phút 15 làm mất vị trí trong hàng. Chủ dự án đã chọn ngưỡng 15 phút; muốn đổi thì đặt biến môi trường `QLAB_QUEUE_TIMEOUT`.
```
- **Lần 5 (13/12/2026, chủ dự án):** ưu tiên L4 ×4 (code tận dụng 4 GPU); chờ 20 phút (L4) / 40 phút (RTX); 3 lần hết hạn chờ hoặc 3 lần đẩy lỗi trên một tài khoản → đổi tài khoản; đẩy lại trên cùng tài khoản trước khi đủ 3 lần. Bỏ "Không dùng L4" của lần 4.
