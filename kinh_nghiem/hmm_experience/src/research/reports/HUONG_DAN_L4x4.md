# Hướng dẫn tận dụng GPU L4 x4

*Dự án HMM-based sequence visual localization. Nhánh `hmm-core-localization` (bản sao: `claude/nice-fermi-l7bzd6`). Bản 1: 28/11/2026. **Bản 2 (hoàn chỉnh): 29/11/2026**, đối chiếu từng mục với code thật trong `kaggle/l4x4/`.*

*Nguồn: Operations Plan v1.3, §3.1–3.5; kinh nghiệm vận hành trên nhánh `hmm-2nd-idea` (`handoff/02_ENGINEERING_OPS_NOTES.md`, `automation/make_dump_nclt.py`, `make_eval_kernel.py`, `make_meta.py`); các lần chạy Kaggle của nhánh này (`research/reports/RUN_REPORT.md`).*

*Mức bằng chứng: [V] đo trên nhánh này; [R] ghi chép từ nhánh `hmm-2nd-idea`; [L] thông số nhà sản xuất hoặc tài liệu; [H] ước lượng, phải đo lại bằng smoke test.*

> **Từ 29/11/2026, tài liệu chuẩn để làm theo là `research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md` (PDF "Chiến lược tối ưu GPU L4 x4").** Tài liệu này giữ lại phần metadata (mục 1), lịch sử thiết kế và kết quả đo (mục 11).

### Cách đọc tài liệu này (bản 2)

- Mục 0–10 là **thiết kế và mã giả** (bản 1). Mã giả giải thích ý tưởng; tên hàm và tham số có thể khác code thật.
- Ở cuối mỗi mục quan trọng có khung **"Cài đặt thật"** chỉ ra file, hàm và điểm khác biệt.
- **Mục 13 là playbook từng bước để chạy nhanh nhất**: cách chia việc lên 4 GPU, cách dùng hết VRAM, công thức ước lượng, bảng tham số, quy trình tinh chỉnh, mã giả đầu–cuối và kinh nghiệm. Muốn chạy ngay thì đọc mục 13 trước.

| Thành phần | Trạng thái | Code |
|---|---|---|
| Launcher S0–S6 (dò phần cứng, stage-in, hàng đợi LPT, spawn NG×WPG, giám sát, merge) | [V] đã chạy 2 phiên L4 x4 (k11, k09) | `kaggle/l4x4/launcher.py`, `common.py`, `worker.py` |
| Đọc trước trọng số model một lần ở tiến trình cha | [S] cài 29/11, test CPU | `launcher.py` (S1, `weights pre-read`) |
| Task 6DoF (k11), hình học (k09) | [V] | `task_k11.py`, `task_k09.py` |
| Task trích descriptor đa model | [S] test CPU, **chưa chạy GPU** | `task_extract.py`, `build_extract.py` |
| Dò batch tự động theo VRAM của từng worker | [S] cài 29/11, test CPU (bật cưỡng bức) | `task_extract.py::_probe_batch`, `choose_batch` |
| Kiểm tra precision BF16 so với FP32 | [S] | `task_extract.py::_ensure_precision` |
| Chia đôi batch khi OOM | [S] test bằng mô hình giả OOM | `task_extract.py::_forward_safe` |
| Giải mã JPEG trên GPU (nvJPEG, mức P2), cache ảnh đã giải mã trong RAM (P3), `torch.compile`, `channels_last` | [H] chưa cài | — |
| Build phiên + monitor từ ngoài | [V] | `build.py`, `monitor.py` |


---

## 0. Tóm tắt một trang

1. **File metadata anh gửi không chứa cấu hình L4.**
    - Nội dung: `"accelerator": "none"`, `"isGpuEnabled": false`, `"isInternetEnabled": false`, `dockerImageVersionId` 28755, Python 3.6.6.
    - Đây là metadata của một notebook CPU mẫu.
    - Muốn có L4 x4 phải khai báo trong `kernel-metadata.json` khi đẩy bằng CLI (mục 1).
    - Trên nhánh `hmm-2nd-idea`, L4 chỉ cấp được qua competition grant. Theo Ops Plan, chỉ được gắn grant này khi điều khoản cuộc thi cho phép.
2. **"96 GB" là 4 vùng nhớ riêng, mỗi vùng 24 GB, nối với nhau qua PCIe (không có NVLink).**
    - Một batch không thể trải lên cả 4 GPU, trừ khi dùng DDP hoặc FSDP.
    - Với việc chính của dự án (trích descriptor, matching), cách nhanh nhất là **4 tiến trình độc lập, mỗi GPU một tiến trình, mỗi tiến trình một phần dữ liệu**.
    - Cách này tương đương "batch × 4" mà không tốn chi phí đồng bộ.
3. **Nút thắt thật là đọc và giải mã ảnh, không phải VRAM.**
    - Trên T4 ta chỉ đo được 2.7–19 ảnh/s [V], quá thấp so với sức tính của GPU.
    - Phải xử lý ba thứ trước khi tăng batch:
        - chép hoặc giải nén dữ liệu sang đĩa cục bộ;
        - đọc trước trọng số mạng một lần cho cả 4 tiến trình;
        - giải mã ảnh một lần rồi cho mọi model dùng chung (RAM 188 GB chứa được).
4. **Batch size chọn bằng dò tự động:**
    - tăng gấp đôi cho tới khi chạm 90% VRAM;
    - sau đó lấy batch **nhỏ nhất** đạt ≥ 97% throughput cao nhất;
    - batch lớn hơn mức bão hoà không nhanh hơn mà chỉ tăng rủi ro OOM.
5. **Chia việc theo hàng đợi chunk động** (work-stealing) thay vì chia cứng 4 phần. GPU nào xong trước thì lấy chunk tiếp theo. Cách này tự cân tải, chạy lại được khi lỗi, và vẫn đúng khi phiên chỉ cấp 1–2 GPU.
6. **HMM vẫn chạy trên CPU.**
    - Toàn bộ E18 (108 lần chạy) chỉ tốn 655 phút CPU-lõi [V], khoảng 11 giờ.
    - Chia cho 5 phiên CPU × 4 vCPU của một tài khoản [R], phần này mất khoảng 35 phút wall.
    - Không nên đốt hạn mức L4 cho HMM.
    - Chỉ tận dụng CPU rảnh của phiên L4 khi GPU đang chạy việc khác.
7. **Ngân sách.**
    - Một giờ L4 x4 trừ 4 GPU-giờ trong hạn mức 30 GPU-giờ/tuần/tài khoản [R], tức khoảng 7.5 giờ wall mỗi tuần mỗi tài khoản.
    - Vì vậy chỉ dùng L4 x4 khi việc chia được ≥ 4 phần và smoke test cho thấy cả 4 GPU bận ≥ 70% thời gian.

---

## 1. Metadata: anh gửi gì, cần gì

### 1.1. File `gpu_l4 - metadata.ipynb`

| Trường | Giá trị trong file | Ý nghĩa |
|---|---|---|
| `kaggle.accelerator` | `"none"` | Không có GPU |
| `kaggle.isGpuEnabled` | `false` | Không có GPU |
| `kaggle.isInternetEnabled` | `false` | Không có Internet; mọi thứ phải lấy từ dataset hoặc bundle |
| `kaggle.dockerImageVersionId` | `28755` | Image cũ (`language_info` ghi Python 3.6.6) |
| Cell duy nhất | Mẫu mặc định của Kaggle (liệt kê `/kaggle/input`) | Không có cấu hình phần cứng |

Kết luận: file này không cho biết cách xin L4. Anh gửi lại lần hai (28/11), file vẫn giống hệt từng byte.

Lý do: khi tải `.ipynb` từ Kaggle, file chỉ chứa template khởi tạo. Hai trường `_uuid` và `_cell_guid` là ID mặc định mà mọi notebook mới đều có. Accelerator mà anh chọn trong Settings **không** được ghi vào file này.

### 1.1b. Cách đọc cấu hình thật của một kernel (đã kiểm chứng 28/11) [V]

Lệnh:

```bash
kaggle kernels pull <owner>/<slug> -p <dir> -m
```

Lệnh này tải về `kernel-metadata.json` có đủ thông tin phần cứng. Ví dụ với kernel `hmm-k07-jist` của nhánh này:

```json
{"enable_gpu": true, "enable_internet": true, "machine_shape": "NvidiaL4",
 "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6b…", "competition_sources": []}
```

Bài học:

- **`machine_shape` chỉ là cấu hình đã xin, không phải phần cứng thực nhận.** Kernel này ghi `NvidiaL4`, nhưng log cho thấy phiên chạy trên T4, vì không có competition grant.
- **Bằng chứng duy nhất về phần cứng thực là cell đầu in `torch.cuda.device_count()` và tên GPU** (mục 4.1).
- Muốn chép cấu hình L4 x4 của một notebook đang chạy được L4 trên web, dùng `pull -m` với slug của notebook đó. Kết quả cho biết `machine_shape`, `docker_image` và `competition_sources` thật. Sau đó dùng làm mẫu cho `kernel-metadata.json` của mình.

Nếu anh tạo notebook trên web, chọn Accelerator "GPU L4 x4" trong Settings (tài khoản phải có quyền), lưu một phiên bản rồi tải `.ipynb` về, thì trường `accelerator` sẽ khác `"none"`. Anh gửi file đó, tôi sẽ đối chiếu.

Khi đẩy bằng CLI, thứ quyết định phần cứng là `kernel-metadata.json`, không phải metadata của file `.ipynb`.

### 1.1c. Cấu hình L4 thật của notebook anh tạo (`acc21/notebookccddee3658`, đọc bằng `pull -m` ngày 28/11) [V]

```json
{"enable_gpu": true, "enable_internet": false, "machine_shape": "NvidiaL4",
 "docker_image": "", "competition_sources": ["gemma-4-developer-agent"]}
```

Nhận xét:

- Trên web, "GPU L4 x4" tương ứng với `machine_shape: "NvidiaL4"` (không phải `NvidiaL4x4`) cộng competition grant `gemma-4-developer-agent`. Không cần ghim docker image.
- Tài khoản `acc21` đã gắn grant, nên các kernel của dự án trên tài khoản này dùng đúng bộ trường trên.
- Cell đầu vẫn phải in số GPU thực nhận (mục 4.1).

### 1.2. `kernel-metadata.json` cho L4 x4 (mẫu từ `make_meta.py` nhánh `hmm-2nd-idea`) [R]

```json
{
  "id": "<account>/<slug>",  "title": "<slug>",  "code_file": "launcher.ipynb",
  "language": "python", "kernel_type": "notebook", "is_private": true,
  "enable_gpu": true, "enable_tpu": false, "enable_internet": false,
  "machine_shape": "NvidiaL4",
  "dataset_sources": ["<owner>/<feature-or-image-dataset>", "<owner>/<offline-bundle>"],
  "competition_sources": ["<chỉ điền khi điều khoản cuộc thi cho phép>"],
  "kernel_sources": [], "model_sources": []
}
```

Lưu ý bắt buộc:

- **Không có grant thì không có L4.**
    - Nhánh `hmm-2nd-idea` xin L4 bằng `machine_shape: "NvidiaL4x4"` cộng `competition_sources: ["gemma-4-developer-agent"]`, và mỗi tài khoản phải tự bấm chấp nhận luật cuộc thi trên web.
    - Không có grant thì Kaggle **âm thầm** cấp GPU mặc định, không báo lỗi [R].
    - Nhánh này đã gặp đúng chuyện đó: kernel k07 xin `NvidiaL4` không kèm grant và bị hạ xuống T4 [V].
- **Tuân thủ.**
    - Ops Plan §2 và §3.4: "Không dùng tài khoản hoặc nguồn competition để né giới hạn; chỉ gắn competition khi job thật sự được phép theo điều khoản của nguồn đó."
    - Việc gắn grant cho job nghiên cứu HMM là quyết định của anh hoặc lab sau khi đọc luật cuộc thi.
    - Tôi **không** tự gắn grant khi chưa được anh xác nhận.
- **Kiểm tra cấp phát ở cell đầu.**
    - Cell đầu luôn in số GPU, tên GPU, VRAM, vCPU, RAM và dung lượng đĩa.
    - Nếu phần cứng thực tế khác phần cứng đã xin, code tự tính lại số shard, batch và ngân sách (mục 3.1).
- **Tài khoản.** Danh sách tài khoản lab đã có quyền L4 nằm trong `handoff/02` của nhánh `hmm-2nd-idea` (cập nhật 05/11/2026). Một tài khoản chỉ có T4 mà nhận kernel L4 thì chạy rất chậm [R], nên phải dựng lại kernel đó trên tài khoản có L4.

---

## 2. Phần cứng một phiên L4 x4 và hệ quả

| Thành phần | Giá trị | Hệ quả thiết kế |
|---|---|---|
| GPU | 4 × NVIDIA L4 (Ada, sm_89), 24 GB GDDR6 mỗi GPU (~23 GB dùng được) [R][L] | 4 tiến trình, mỗi GPU một tiến trình |
| Tính toán / GPU | FP16/BF16 tensor ≈ 121 TFLOPS dense, gấp khoảng 2× T4 (65 TFLOPS FP16); **có BF16**, T4 thì không [L] | Dùng BF16 autocast; kiểm tra độ lệch so với FP32 |
| Băng thông VRAM | ≈ 300 GB/s, gần bằng T4 (320 GB/s) [L] | Model nhỏ bị giới hạn bởi băng thông và input, không phải FLOPS |
| Kết nối giữa các GPU | PCIe, **không NVLink** [L] | DDP hoặc model-parallel tốn phí all-reduce; với suy luận thì tránh |
| CPU / RAM | 48 vCPU, ≈ 188 GB RAM [R] | Khoảng 10 DataLoader worker mỗi GPU; cache ảnh đã giải mã trong RAM |
| Đầu vào | `/kaggle/input` là ổ mạng, chậm khi nhiều tiến trình cùng đọc [R] | Stage-in sang đĩa cục bộ; đọc trước trọng số |
| Đầu ra | `/kaggle/working` tối đa 20 GB, được giữ lại | Gói một file `.tar`, tránh hàng nghìn file nhỏ |
| Hạn mức | 2 phiên GPU/tài khoản; 30 GPU-giờ/tuần; L4 x4 tính 4 GPU-giờ cho mỗi giờ [R] | Phải giữ cả 4 GPU luôn bận |

Ba bài học đo được trên nhánh `hmm-2nd-idea` [R]:

- `torch.hub` chép checkpoint từ `/kaggle/input` với tốc độ khoảng 1 MB/s, mỗi worker chép lại một lần (DINOv2 mất khoảng 15 phút). Cách sửa: tạo symlink checkpoint vào `~/.cache/torch/hub/checkpoints` trước khi chạy.
- 4 worker cùng đọc trọng số từ ổ mạng mất khoảng 490 s mỗi worker, trong khi phần trích xuất chỉ mất khoảng 30 s. Cách sửa: tiến trình cha đọc mọi file trọng số **một lần** bằng 16 luồng vào page cache.
- Kernel Kaggle chạy dưới dạng notebook đã chuyển đổi, nên phải **ghi `worker.py` ra file rồi `subprocess.Popen`**, không dùng `multiprocessing` fork trong notebook.

---

## 3. Chọn chiến lược theo loại việc

| Loại việc trong dự án | Chiến lược | Không nên |
|---|---|---|
| A. Trích descriptor (NetVLAD, CosPlace, SALAD, MegaLoc, JIST, SeqVLAD…) trên nhiều dataset | **Data-parallel bằng tiến trình độc lập**: hàng đợi chunk, 4 worker, giải mã một lần cho N model, ghép theo ID | `nn.DataParallel` (một tiến trình, nghẽn GIL, GPU0 quá tải); DDP (không có gradient nên không cần đồng bộ) |
| B. Matching / 6DoF (SuperPoint + LightGlue + PnP, k05/k11) và hình học (k09) | 3 tầng nối ống: keypoint (chia theo ảnh) → matching (chia theo query, cân bằng theo số cặp) → RANSAC/PnP trên pool CPU chạy song song | Chạy PnP tuần tự sau khi GPU xong (GPU ngồi chờ) |
| C. Nhiều job nhỏ độc lập (JIST/SeqVLAD từng dataset, ablation) | `CUDA_VISIBLE_DEVICES = i % NG`; nhiều job trên một GPU nếu mỗi job dùng < 25% GPU | Giả định luôn có 4 GPU |
| D. Training (chưa có trong kế hoạch hiện tại; emission là logistic chạy trên CPU) | DDP qua `torchrun --nproc_per_node=NG`, batch toàn cục = NG × batch mỗi GPU; FSDP chỉ khi model + optimizer > ~20 GB mỗi GPU | FSDP cho suy luận |
| E. HMM trên feature bank (E18, e15, MSLS) | CPU vector hoá, chạy song song `--par` trên phiên CPU (không tốn hạn mức GPU) | Mở L4 x4 chỉ để làm máy 48 lõi, trừ khi rất gấp |

"Dùng hết 96 GB để có batch lớn" chỉ có nghĩa thực ở loại D (DDP: 4 × batch mỗi GPU).

Ở loại A và B, descriptor của từng ảnh không phụ thuộc batch (BN ở chế độ eval). 4 tiến trình độc lập **đã là** batch × 4. Phần VRAM còn dư nên dùng để chạy nhiều model cùng lúc trên một batch đã giải mã.

---

## 4. Kiến trúc chuẩn "một phiên = 4 GPU bận"

```
Tiến trình cha (launcher, trong notebook)
 ├─ S0 probe: số GPU/VRAM/vCPU/RAM/đĩa, in "requested vs actual"
 ├─ S1 stage-in: giải nén ảnh vào đĩa cục bộ, đọc trước trọng số (16 luồng), symlink hub cache
 ├─ S2 manifest: danh sách task → chunk (mỗi chunk 2–5 phút GPU), ghi queue/ + manifest.json
 ├─ S3 spawn: NG tiến trình GPU (CUDA_VISIBLE_DEVICES=i) + pool CPU (PnP/RANSAC/HMM nếu có)
 ├─ S4 giám sát: heartbeat 60 s, nvidia-smi 30 s, thu hồi chunk của worker chết
 ├─ S5 merge + validate: theo ID, đủ/không trùng/hữu hạn/chuẩn L2, SHA-256
 └─ S6 đóng gói: dump.tar + manifest.json + log + gpu_util.csv → /kaggle/working
Tiến trình GPU i (worker.py)
 ├─ nạp model một lần, BF16 autocast, cudnn.benchmark, channels_last (CNN)
 ├─ dò batch (chỉ ở chunk đầu), kiểm tra precision BF16 so với FP32 (256 ảnh)
 └─ vòng lặp: nhận chunk → DataLoader → mọi model → ghi part (atomic) → đánh dấu done → heartbeat
```

### 4.1. S0: dò phần cứng và thích nghi

```python
def probe_hardware(requested_gpus=4):
    NG   = torch.cuda.device_count()
    gpus = [(torch.cuda.get_device_name(i),
             torch.cuda.get_device_properties(i).total_memory / 2**30) for i in range(NG)]
    ncpu = os.cpu_count(); ram = psutil.virtual_memory().total / 2**30
    disk = shutil.disk_usage("/kaggle/working").free / 2**30
    print(f"python {sys.version.split()[0]} torch {torch.__version__} cuda {torch.version.cuda}")
    print(f"requested {requested_gpus}xL4 | actual {NG} x {gpus} | vCPU {ncpu} | RAM {ram:.0f} GB | disk {disk:.0f} GB")
    bf16 = NG > 0 and torch.cuda.is_bf16_supported()      # L4: True, T4: False
    if NG < requested_gpus:
        log_event("tier_mismatch", requested=requested_gpus, actual=NG)  # ghi vào manifest, không dừng
    if NG == 0 and not ALLOW_CPU_FALLBACK:
        sys.exit("no GPU: stop (khong chay extraction tren CPU)")
    return dict(NG=max(NG, 1), ncpu=ncpu, ram_gb=ram,
                amp=torch.bfloat16 if bf16 else torch.float16,
                vram_gb=min(g[1] for g in gpus) if gpus else 0)
```

### 4.2. S1: stage-in (bước quyết định tốc độ)

```python
def stage_in(hw, local="/kaggle/tmp"):
    # (a) ảnh: giải nén tar trong dataset ra đĩa cục bộ, nhiều tar thì giải nén song song
    tars = glob("/kaggle/input/**/img_*.tar", recursive=True)
    with ThreadPoolExecutor(8) as ex: list(ex.map(lambda t: untar(t, local), tars))
    # (b) checkpoint: symlink vào hub cache để torch.hub không chép 1 MB/s cho mỗi worker
    hub = os.path.expanduser("~/.cache/torch/hub/checkpoints"); os.makedirs(hub, exist_ok=True)
    for f in glob("/kaggle/input/**/checkpoints/*", recursive=True):
        dst = os.path.join(hub, os.path.basename(f))
        if not os.path.exists(dst): os.symlink(f, dst)
    # (c) đọc trước MỌI file trọng số một lần vào page cache (16 luồng, khối 64 MB)
    wf = [f for f in glob("/kaggle/input/**/*", recursive=True)
          if f.endswith((".pth", ".pt", ".ckpt", ".bin", ".safetensors", ".pth.tar"))]
    def _rd(f):
        with open(f, "rb") as h:
            while h.read(64 << 20): pass
        return os.path.getsize(f)
    t = time.time(); nb = sum(ThreadPoolExecutor(16).map(_rd, wf))
    print(f"weights pre-read {len(wf)} files {nb/1e9:.2f} GB in {time.time()-t:.0f}s")
```

> **Cài đặt thật (`launcher.py`, S1).**
> - Không giải nén tar: dataset Kaggle đã được giải nén sẵn khi mount.
> - Launcher dò toàn bộ `/kaggle/input` một lần và lập chỉ mục `key → đường dẫn` cho từng task (hàm `key` / `accept` của task; nếu bộ lọc theo slug tìm được dưới 50 % thì tự dò lại không cần slug).
> - Sau đó đọc trước mọi file ảnh cần dùng bằng 32 luồng vào page cache. Đo được: 11 246 ảnh, 5.6 GB, trong 20 s [V].
> - File trọng số (`.pth/.pt/.ckpt/.bin/.safetensors/.pkl`, dưới 4 GB mỗi file) được đọc trước bằng 16 luồng (cài 29/11).
> - Checkpoint SuperPoint/LightGlue được chép một lần vào hub cache.

### 4.3. S2: manifest và hàng đợi chunk động

Chia cứng `rows i::NG` (cách của `make_dump_nclt.py`) dùng tốt khi mọi ảnh giống nhau và chỉ có một dataset. Khi có nhiều task khác cỡ (nhiều dataset, cặp matching có số keypoint khác nhau), dùng hàng đợi chunk:

```python
def build_queue(tasks, chunk_sec=180, est_ips=60):
    """tasks: [{task_id, kind, dataset, ids:[...], paths:[...], models:[...]}]"""
    os.makedirs("queue/todo"); os.makedirs("queue/claimed"); os.makedirs("queue/done")
    manifest = {"run_id": RUN_ID, "created": now(), "tasks": {}, "chunks": []}
    for t in tasks:
        n = len(t["ids"]); per = max(64, int(chunk_sec * est_ips / max(1, len(t["models"]))))
        manifest["tasks"][t["task_id"]] = {"n": n, "ids_sha": sha256(t["ids"])}
        for c, s in enumerate(range(0, n, per)):
            ch = {"chunk": f"{t['task_id']}__{c:05d}", "task_id": t["task_id"], "rows": [s, min(n, s + per)]}
            manifest["chunks"].append(ch); write_json(f"queue/todo/{ch['chunk']}.json", ch)
    # LPT: chunk lớn hoặc chậm (model nặng, ảnh to) lên đầu hàng để tránh đuôi dài
    manifest["chunks"].sort(key=lambda c: -est_cost(c))
    write_json("manifest.json", manifest); return manifest

def claim_next(worker):
    for f in sorted(os.listdir("queue/todo")):           # sắp theo chi phí (tiền tố ưu tiên)
        try:
            os.rename(f"queue/todo/{f}", f"queue/claimed/{worker}__{f}")   # atomic: chỉ 1 worker thắng
            return read_json(f"queue/claimed/{worker}__{f}")
        except FileNotFoundError:
            continue                                      # worker khác đã lấy, thử chunk sau
    return None
```

Lợi ích của hàng đợi động:

- GPU nhanh làm nhiều hơn.
- Worker chết thì chunk được trả lại hàng đợi.
- Chạy lại phiên thì chunk đã có `done/` được bỏ qua.
- Phiên chỉ có 2 GPU vẫn đúng.

> **Cài đặt thật (`common.py`).**
> - Hàng đợi là thư mục `queue/todo/p<rank>__<task>__<uid>.json`. Rank theo LPT: unit có `cost` lớn nhất đứng đầu.
> - `claim_next(worker, prefer)` lấy unit bằng `os.rename` nguyên tử. Worker ưu tiên unit của task nó đã nạp (`prefer`), để không phải nạp lại model.
> - `mark_done` ghi `parts/<uid>.json`. `release` trả unit về hàng đợi, tối đa 2 lần thử. `reclaim_worker` thu hồi unit của worker đã chết.
> - Với task trích xuất, một unit là 768 ảnh liên tiếp của một part (`unit_imgs` chỉnh được trong cfg).

### 4.4. S3: khởi chạy worker (không dùng fork trong notebook)

```python
def spawn_workers(hw, cpu_for_side_jobs=0):
    NG = hw["NG"]
    cpu_gpu = (hw["ncpu"] - cpu_for_side_jobs) // NG       # 48 vCPU, 4 GPU → 12; trừ 2 cho main → nw=10
    open("/kaggle/tmp/worker.py", "w").write(WORKER_SRC)
    procs = []
    for i in range(NG):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), WORKER=str(i), NG=str(NG),
                   NUM_WORKERS=str(max(2, cpu_gpu - 2)),
                   OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",   # chống tranh chấp luồng giữa 4 tiến trình
                   PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
        procs.append(subprocess.Popen([sys.executable, "/kaggle/tmp/worker.py"], env=env,
                     stdout=open(f"/kaggle/working/logs/worker{i}.log", "w"), stderr=subprocess.STDOUT))
    return procs
```

> **Cài đặt thật (`launcher.py`, S3).**
> - Số worker là `NW = NG × WPG`, với `WPG = min(--wpg, vCPU // (3·NG))`. 48 vCPU và 4 GPU thì WPG tối đa là 4.
> - Mỗi worker là một `subprocess.Popen(worker.py)` với các biến môi trường:
>   - `CUDA_VISIBLE_DEVICES = i mod NG`;
>   - `WORKER`, `WPG`;
>   - `CV_THREADS = OMP_NUM_THREADS = vCPU // NW − 1` (số DataLoader worker của task trích xuất);
>   - `TORCH_THREADS = min(4, …)`;
>   - `PYTORCH_CUDA_ALLOC_CONF = expandable_segments:True`.
> - Worker nạp model **một lần** (`prepare`) và giữ trong `ctx["models"]`. Mọi task cùng loại dùng chung.

### 4.5. Worker: vòng lặp chính

```python
# worker.py: một GPU, nhìn thấy đúng 1 thiết bị cuda:0
torch.backends.cudnn.benchmark = True                    # kích thước ảnh cố định cho mỗi model
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
dev = "cuda:0"; WK = int(os.environ["WORKER"])
MODELS = {name: build_model(name).eval().to(dev) for name in MODEL_LIST}   # nạp MỘT lần
for m in MODELS.values():
    if is_cnn(m): m.to(memory_format=torch.channels_last)
AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

BS = None
while (ch := claim_next(f"w{WK}")) is not None:
    if os.path.exists(f"queue/done/{ch['chunk']}"): continue       # resume
    task = TASKS[ch["task_id"]]; s, e = ch["rows"]
    ids, paths = task["ids"][s:e], task["paths"][s:e]
    if BS is None:                                                   # chỉ làm ở chunk đầu
        BS = probe_batch(MODELS, task, dev, AMP)                    # mục 5.1
        PREC = precision_check(MODELS, paths[:256], dev, AMP)       # mục 5.2 → AMP hoặc FP32
    dl = make_loader(paths, BS, task)                                # mục 5.3
    out = {n: np.empty((len(ids), MODELS[n].dim), np.float16) for n in MODELS}
    t0 = time.time(); k = 0
    with torch.inference_mode():
        for x_u8, idx in dl:                       # x_u8: uint8 NCHW đã giải mã ở độ phân giải gốc chung
            x_u8 = x_u8.to(dev, non_blocking=True)
            for n, m in MODELS.items():            # giải mã một lần, N model dùng chung
                x = preprocess_gpu(x_u8, m.size, m.mean, m.std)   # resize + chuẩn hoá trên GPU
                with torch.autocast("cuda", dtype=PREC[n], enabled=PREC[n] != torch.float32):
                    y = m(x)
                out[n][idx.numpy()] = F.normalize(y.float(), dim=1).cpu().numpy().astype(np.float16)
            k += len(idx); heartbeat(WK, ch, k, len(ids), k / (time.time() - t0))
    for n in out: assert np.isfinite(out[n].astype(np.float32)).all()
    save_atomic(f"parts/{ch['chunk']}.npz", ids=np.array(ids), rows=np.arange(s, e), **out)
    touch(f"queue/done/{ch['chunk']}")
```

Ghi chú:

- `save_atomic` ghi ra `*.tmp` rồi `os.replace`, nên chunk dang dở không bao giờ bị coi là xong.
- Đầu ra là FP16 đã chuẩn hoá L2, giống feature bank hiện tại (`hmmloc/data.py`).

---

> **Cài đặt thật (`worker.py` + `task_extract.py::run_unit`).** Vòng lặp nhận unit → `prepare` (một lần mỗi task) → `run_unit` → `mark_done`. Trong `run_unit` của trích xuất:
> 1. precision (16 ảnh thật, một lần mỗi model);
> 2. dò batch (một lần mỗi kích thước và bộ model);
> 3. DataLoader giải mã ảnh **một lần** ở kích thước giải mã;
> 4. mỗi model resize trên GPU về input riêng, chạy ở precision đã chọn (`_forward_safe`);
> 5. chuẩn hoá L2, chuyển sang FP16, ghi `parts/<uid>.npz`.
>
> Heartbeat ghi tối đa 20 s một lần. Launcher giết worker im lặng quá `hb_max` = 900 s, rồi thu hồi unit của nó.

## 5. Batch size, precision, input pipeline

### 5.1. Dò batch: tăng gấp đôi tới 90% VRAM, rồi chọn batch nhỏ nhất đã bão hoà

```python
def probe_batch(models, task, dev, amp, start=16, cap=1024, headroom=0.10, warm=2, rep=3):
    total = torch.cuda.get_device_properties(dev).total_memory
    H, W = task["decode_size"]; res = {}; bs = start
    while bs <= cap:
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(dev)
            x = torch.randint(0, 255, (bs, 3, H, W), dtype=torch.uint8, device=dev)
            run = lambda: [m(preprocess_gpu(x, m.size, m.mean, m.std)) for m in models.values()]
            with torch.inference_mode(), torch.autocast("cuda", dtype=amp):
                for _ in range(warm): run()
                torch.cuda.synchronize(); t = time.perf_counter()
                for _ in range(rep): run()
                torch.cuda.synchronize()
            ips = rep * bs / (time.perf_counter() - t)
            peak = torch.cuda.max_memory_reserved(dev)       # reserved, đã tính phân mảnh
            if peak > (1 - headroom) * total: break         # chừa 10% VRAM (Ops Plan §3.2)
            res[bs] = ips; bs *= 2
        except torch.cuda.OutOfMemoryError:
            break
    best = max(res.values())
    bs_opt = min(b for b, v in res.items() if v >= 0.97 * best)   # nhỏ nhất đạt 97% đỉnh
    log_event("batch_probe", table=res, chosen=bs_opt); return bs_opt
```

Ghi chú:

- Bảng `res` (batch → ảnh/s) được ghi vào manifest. Đó là bằng chứng batch được chọn theo đo đạc, không phải đoán.
- Với ViT (DINOv2, SALAD, MegaLoc), kiểm tra PyTorch dùng `scaled_dot_product_attention` (flash hoặc mem-efficient trên sm_89).
- `torch.compile` chỉ bật khi mỗi worker có > ~30 phút GPU. Thời gian biên dịch (1–3 phút mỗi model, nhân 4 tiến trình) phải được bù lại [H]. Nếu bật thì đệm batch cuối cho đủ kích thước để tránh biên dịch lại.

> **Cài đặt thật (`task_extract.py::_probe_batch`, `choose_batch`).**
> - Khác mã giả ở trên ở 4 điểm:
>   - bắt đầu từ bs = 8;
>   - ngân sách bộ nhớ là **phần VRAM của worker**, `(1 − 0.10) × VRAM / WPG`, vì WPG worker dùng chung một GPU;
>   - đo trên **toàn bộ model của task chạy nối tiếp**, đúng như lúc chạy thật;
>   - mỗi mức bs gồm 1 lần chạy khởi động và 2 lần chạy đo.
> - Trên CPU, phép dò bị tắt và dùng luật dự phòng `bs = max(4, 48·322²/(H·W))`, trừ khi đặt `EXTRACT_PROBE_CPU=1` (dùng cho test).

### 5.2. Kiểm tra precision (bắt buộc trước khi chạy dài)

```python
def precision_check(models, paths256, dev, amp, cos_min=0.999, top1_min=0.995):
    x = load_batch(paths256).to(dev); prec = {}
    for n, m in models.items():
        with torch.inference_mode():
            y32 = F.normalize(m(preprocess_gpu(x, m.size, m.mean, m.std)).float(), dim=1)
            with torch.autocast("cuda", dtype=amp):
                ylo = F.normalize(m(preprocess_gpu(x, m.size, m.mean, m.std)).float(), dim=1)
        cos = (y32 * ylo).sum(1)                                    # độ lệch từng ảnh
        top1 = (torch.argmax(y32 @ REF32[n].T, 1) == torch.argmax(ylo @ REF32[n].T, 1)).float().mean()
        prec[n] = amp if (cos.min() >= cos_min and top1 >= top1_min) else torch.float32
        log_event("precision", model=n, cos_min=float(cos.min()), top1_agree=float(top1), use=str(prec[n]))
    return prec
```

Ghi chú:

- `REF32[n]` là descriptor FP32 của một tập database nhỏ (calibration), tính ngay trong worker.
- Bước này cũng là **kiểm tra tiền xử lý**: so `preprocess_gpu` với pipeline tham chiếu PIL hoặc torchvision trên CPU (cos ≥ 0.999).
- Lỗi A28 (JIST bị trích ở 384×384 thay vì 480×640) chính là lỗi tiền xử lý. Mỗi model phải khai báo `size`, `mean`, `std` và cách resize đúng như repo gốc.

> **Cài đặt thật (`task_extract.py::_ensure_precision`).**
> - Không dùng `REF32` (database tham chiếu).
> - Thay vào đó: BF16 chỉ được giữ khi cosine nhỏ nhất ≥ 0.999 trên 16 ảnh thật **và** láng giềng gần nhất trong batch không đổi.
> - NetVLAD luôn FP32. Kết quả ghi ở `checks.<task>.precision` dạng `[dtype, min_cos, nn_agree]`.

### 5.3. Input pipeline: ba mức, chọn mức thấp nhất đủ nuôi GPU

| Mức | Cách làm | Khi nào |
|---|---|---|
| P1 | `DataLoader(num_workers=10, pin_memory=True, persistent_workers=True, prefetch_factor=4)`, đọc từ **đĩa cục bộ**, `worker_init_fn` đặt `torch.set_num_threads(1)`, `cv2.setNumThreads(0)` | Mặc định |
| P2 | Worker CPU chỉ đọc **bytes** JPEG, giải mã theo batch trên GPU bằng `torchvision.io.decode_jpeg(list_bytes, device="cuda")` (nvJPEG), resize trên GPU | Dataset JPEG (RobotCar, CMU, MSLS) khi P1 vẫn dưới 70% util; PNG (Nordland, 4Seasons) thì vẫn giải mã trên CPU |
| P3 | **Giải mã một lần vào RAM**: mảng `uint8 [N,H,W,3]` trong shared memory hoặc memmap trên đĩa cục bộ, mọi model và mọi lần chạy đọc lại | Nhiều model trên cùng dataset. Ví dụ 10 000 ảnh 480×640 chỉ chiếm khoảng 9.2 GB, vừa RAM 188 GB |

```python
def make_loader(paths, bs, task):
    ds = DecodeDataset(paths, decode_size=task["decode_size"])     # trả về uint8 CHW, chưa chuẩn hoá
    return DataLoader(ds, batch_size=bs, shuffle=False, num_workers=NUM_WORKERS,
                      pin_memory=True, persistent_workers=True, prefetch_factor=4,
                      worker_init_fn=lambda _: (torch.set_num_threads(1), cv2.setNumThreads(0)))

def preprocess_gpu(x_u8, size, mean, std):          # x_u8 trên GPU
    x = x_u8.float().div_(255)
    if x.shape[-2:] != size: x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)
```

Gửi `uint8` lên GPU rồi mới chuyển sang float và chuẩn hoá. Lượng dữ liệu đi qua PCIe giảm 4 lần so với gửi float32.

---

> **Cài đặt thật.**
> - Chỉ mức **P1** đã được cài (`_loader`: PIL đọc ảnh và resize về kích thước giải mã, uint8, `num_workers = CV_THREADS`, `pin_memory`, `prefetch_factor = 4`). Resize và chuẩn hoá cho từng model làm trên GPU (`_prep`, bilinear antialias).
> - P2 (nvJPEG) và P3 (cache RAM) là [H]. Chỉ cài khi smoke cho thấy GPU dưới 70 % (mục 13.4).

## 6. Matching và 6DoF (k05/k11) và hình học (k09): ống 3 tầng

```python
# Tầng M1 (GPU, chia theo ẢNH): SuperPoint một lần cho mỗi ảnh xuất hiện trong các cặp
imgs = unique(pairs.query) ∪ unique(pairs.db)
queue_chunks(imgs, task="sp")              # worker: keypoint top-K=2048, desc FP16 → parts/sp_*.npz

# Tầng M2 (GPU, chia theo QUERY, LPT theo số cặp × K): LightGlue
#   nạp feature của shard vào RAM; cắt mọi ảnh về đúng K keypoint để batch được B cặp một lần;
#   nếu bản LightGlue không hỗ trợ batch có mask, chạy 2 tiến trình mỗi GPU (mỗi tiến trình bs=1).
for chunk in claim_loop("lg"):
    for batch in batched(chunk.pairs, B):
        m = lightglue(feats[batch.q], feats[batch.d])           # flash attention, early-stop mặc định
        cpu_q.put((batch.ids, m.cpu()))                         # đẩy sang tầng M3, GPU không chờ

# Tầng M3 (CPU pool ~36 tiến trình, chạy SONG SONG với M2): RANSAC/PnP/MAGSAC
with ProcessPoolExecutor(36) as ex:
    for ids, m in iter(cpu_q.get, None):
        ex.submit(pnp_or_fundamental, ids, m)       # k09: cv2 MAGSAC + try/except (A29) → 0 inlier
```

Ý chính:

- Tầng M1 và M2 không lặp keypoint: mỗi ảnh chỉ trích một lần, dù nằm trong nhiều cặp.
- Tầng M3 dùng 36 lõi CPU trong lúc GPU chạy tầng M2.
- Với k09, phần nặng là MAGSAC trên CPU, nên 48 vCPU của phiên L4 có ích thật.

---

## 7. Giám sát, merge, đóng gói

### 7.1. Giám sát trong phiên (tiến trình cha)

```python
while any(p.poll() is None for p in procs):
    time.sleep(60)
    util = nvidia_smi("utilization.gpu,memory.used")             # ghi gpu_util.csv mỗi 30–60 s
    hb = [read_json(f"hb/w{i}.json") for i in range(NG)]          # run_id, chunk, done/total, ips, eta
    print(fmt(time.time() - T0, util, hb), flush=True)            # 1 dòng/phút; không bao giờ in secret
    for i, p in enumerate(procs):
        if p.poll() not in (None, 0):                             # worker chết: trả chunk về hàng đợi
            for f in glob(f"queue/claimed/w{i}__*"):
                if not os.path.exists("queue/done/" + chunk_of(f)): os.rename(f, "queue/todo/" + chunk_of(f))
            procs[i] = respawn(i)                                  # tối đa 2 lần mỗi GPU, sau đó bỏ GPU đó
```

### 7.2. Merge có kiểm tra (S5)

```python
def merge(manifest):
    for tid, t in manifest["tasks"].items():
        n = t["n"]; cover = np.zeros(n, np.int32); out = {}
        for f in sorted(glob(f"parts/{tid}__*.npz")):
            z = np.load(f); r = z["rows"]; cover[r] += 1
            for m in MODEL_LIST:
                out.setdefault(m, np.empty((n, z[m].shape[1]), np.float16))[r] = z[m]
        assert (cover == 1).all(), f"{tid}: missing={int((cover==0).sum())} dup={int((cover>1).sum())}"
        assert sha256(concat_ids_in_order(tid)) == t["ids_sha"]          # đúng thứ tự ID gốc
        for m, X in out.items():
            Xf = X.astype(np.float32); nrm = np.linalg.norm(Xf, axis=1)
            assert np.isfinite(Xf).all() and np.abs(nrm - 1).max() < 1e-2
            np.save(f"dump/{m}/{tid}.npy", X)
            manifest["outputs"][f"{m}/{tid}"] = {"n": n, "dim": X.shape[1], "dtype": "float16",
                "sha256": sha256_file(f"dump/{m}/{tid}.npy"), "precision": PREC_USED[m],
                "batch": BS_USED[m], "gpu": GPU_NAME, "img_per_s": IPS[m]}
    subprocess.run(["tar", "-cf", "/kaggle/working/dump.tar", "dump", "manifest.json", "logs", "gpu_util.csv"])
```

Sau khi kéo `dump.tar` về:

- Kiểm tra lại SHA-256 từ manifest.
- Ghi một hàng `research/registry/runs.jsonl` cho mỗi output, theo đúng evidence policy.

### 7.3. Giám sát từ ngoài (máy điều phối, một monitor duy nhất vì API giới hạn theo IP)

| Trạng thái | Ngưỡng | Hành động |
|---|---|---|
| Queued, chưa có output | L4: 8 phút; T4: 10 phút; CPU: 5 phút | Xoá kernel, đẩy lại (≤ 5 lần, có backoff). Vẫn kẹt thì chuyển sang T4. Code tự thích nghi nhờ mục 4.1 |
| Running, không có log mới | > 2 chu kỳ heartbeat (> 2–4 phút) | Đọc log và checkpoint. Chưa chắc là treo thì không huỷ |
| Lỗi xác thực hoặc hạn mức | Ngay khi thấy | Không retry mù. Chuyển tài khoản (nếu được phép) hoặc đưa việc vào danh sách chờ |
| Hoàn tất | — | Kéo output có chọn lọc (`--pull-pattern`, tránh lỗi 429), kiểm tra manifest, ghi registry |

CLI Kaggle 2.2.5 không có lệnh huỷ kernel. Muốn dừng, phải xoá kernel hoặc đẩy phiên bản mới. Vì vậy smoke test phải ngắn.

---

> **Cài đặt thật (`launcher.py` S4–S6, `monitor.py`).**
> - Launcher in một dòng mỗi 60 s: todo / run / done / failed và util, VRAM từng GPU. `nvidia-smi` được lấy mẫu mỗi 30 s vào `gpu_util.csv`.
> - Worker chết thì thu hồi unit và respawn (tối đa 2 lần mỗi slot). Worker treo (không có heartbeat quá 900 s) thì bị giết.
> - Merge gọi `merge` của từng task. Với trích xuất: kiểm phủ, kiểm L2, rồi ghi `dump/<model>/<tag>.npy`.
> - Kết quả cuối gồm:
>   - `manifest.json`: số GPU thật, workers, wpg, events, checks, `gpu_util_mean`, `t4_equiv_min`, `wall_min`, SHA-256 của file kết quả;
>   - `unit_walls.csv` (thời gian từng unit);
>   - `gpu_util.csv`.
> - Ở phía ngoài, `monitor.py` theo dõi tất cả kernel bằng một tiến trình duy nhất: QUEUED quá 8 phút (L4) thì xoá và đẩy lại; COMPLETE thì tải output.

## 8. Áp dụng cho việc đang chờ của dự án

| Việc (STATE.md) | Thiết kế trên L4 x4 | Tại sao |
|---|---|---|
| k11 6DoF còn lại (cmu1, cmu2, 4s, 4s3) | **Một phiên**: hàng đợi gồm 4 cảnh, ống M1→M2→M3 (mục 6); PnP trên 36 lõi CPU | Bốn cảnh độc lập, vừa đủ 4 GPU. Chạy tuần tự trên T4 thì mất 4 lần thời gian một cảnh (k05 v2 RobotCar mất 19.5 phút trên T4 [V]) |
| k12 SeqVLAD cmu | Thêm vào **cùng hàng đợi** của phiên trên (chunk nhỏ, GPU nào rảnh thì làm) | Lấp chỗ trống ở cuối phiên, không mở phiên riêng |
| k09 hình học (chạy lại vì A29) | GPU: keypoint và match; CPU: MAGSAC (36–40 lõi) | Nặng phần CPU, hợp với 48 vCPU |
| CaseVPR hoặc descriptor mới (khi có trọng số) | Mục 4–5: một lượt giải mã, N model, 6 dataset trong một hàng đợi | Chi phí giải mã chỉ trả một lần |
| e15 vmodels, MSLS e07, HMM | **Phiên CPU**, `--par` theo số lõi; không dùng L4 | 655 phút CPU cho toàn bộ E18 [V]; không đáng 4 GPU-giờ/giờ |

Ước lượng [H], phải xác nhận bằng smoke test:

- Phiên k11 + k12 trên L4 x4 mất khoảng 25–40 phút wall, tương đương 1.7–2.7 GPU-giờ.
- Chạy tuần tự trên T4 thì mất khoảng 100+ phút wall.
- Lợi ích chính là **wall-clock và số lần đẩy kernel**, không phải tiết kiệm GPU-giờ.

---

## 9. Checklist trước khi đẩy một phiên L4 x4

1. Người dùng đã xác nhận được phép gắn competition grant cho job này. Tài khoản đã chấp nhận luật cuộc thi.
2. `python3 tests/test_hmm_core.py` pass (Gate G0) với việc có phụ thuộc HMM.
3. Mã đã chạy được trên **T4 (rẻ)** với `SMOKE=1` (khoảng 2% mỗi task, ≤ 10 phút): merge OK, manifest OK.
4. Smoke ngắn trên L4 x4 (≤ 10 phút ≈ 0.7 GPU-giờ). Ghi lại:
    - NG thực tế, VRAM;
    - bảng dò batch, kết quả kiểm tra precision;
    - ảnh/s trên mỗi GPU;
    - **util trung bình của từng GPU**.
5. Dưới 70% util thì sửa input pipeline (P1 → P2/P3) **trước** khi chạy đầy đủ. Không tăng batch để chữa.
6. Ước lượng wall = tổng chi phí chunk / (NG × ảnh/s thực tế), cộng 30% biên an toàn. GPU-giờ = 4 × wall. So với hạn mức còn lại của tài khoản.
7. Output là một file `tar` < 20 GB, có manifest và SHA-256. Không ghi token hoặc secret vào log hay output.
8. Sau khi xong: ghi registry, cập nhật STATE, FINDINGS, ISSUES; ghi util thực tế để hiệu chỉnh lần sau.

---

## 10. Sai lầm thường gặp (đều đã xảy ra hoặc suýt xảy ra)

| Sai lầm | Hậu quả | Cách tránh |
|---|---|---|
| Xin `NvidiaL4` mà không có grant | Âm thầm nhận T4 (k07) [V] | Cell đầu in "requested vs actual"; code tự thích nghi |
| 4 worker cùng đọc trọng số hoặc chép hub từ `/kaggle/input` | Mất khoảng 490 s mỗi worker; DINOv2 mất 15 phút [R] | Đọc trước bằng 16 luồng; symlink hub |
| `nn.DataParallel` hoặc DDP cho suy luận | Nghẽn GPU0 hoặc phí đồng bộ vô ích | 4 tiến trình độc lập |
| Mỗi tiến trình 48 luồng OMP | Tranh chấp CPU, chậm hơn | `OMP_NUM_THREADS=2` mỗi tiến trình GPU; 1 luồng mỗi DataLoader worker |
| Tăng batch khi GPU đói dữ liệu | Không nhanh hơn, dễ OOM | Đo util; sửa pipeline (mục 5.3) |
| FP16 trên T4 với ViT | Có thể tràn số ở LayerNorm hoặc attention | L4 dùng BF16; luôn chạy `precision_check` |
| Resize trên GPU khác pipeline gốc | Descriptor lệch, kết quả sai (giống A28) | So cos với pipeline CPU tham chiếu |
| Hàng nghìn file nhỏ trong `/kaggle/working` | Kéo output chậm, dễ gặp 429 | Một file `tar` + `--pull-pattern` |
| Dùng phiên L4 x4 chỉ để chạy HMM CPU | Đốt 4 GPU-giờ/giờ | Dùng phiên CPU; chỉ ghép HMM vào CPU rảnh của phiên GPU |

---

## 11. Kết quả triển khai thực tế (28/11/2026) [V]

Mã nguồn: `kaggle/l4x4/`. Gồm `launcher.py`, `worker.py`, `common.py` (hàng đợi file), `task_k11.py`, `task_k09.py`, `build.py`, `monitor.py` và test cục bộ `test_runner_local.py`.

| Phiên | Việc | Khối lượng (phút tương đương T4) | Wall launcher | GPU util trung bình | Merge |
|---|---|---|---|---|---|
| `acc21/hmm-l4-k11` | 6DoF 4 cảnh (cmu1, cmu2, office_loop, old_town), 134 unit | 143.5 | **9.98 phút** | 72–75 % | 0 thiếu / 0 trùng |
| `acc25/hmm-l4-k09` | Geometry 7 chunk (≈ 51 000 cặp), 89 unit | 86.9 | **8.45 phút** | 81–84 % | 0 thiếu / 0 trùng |

Cấu hình thực nhận đúng như đã xin: 4 × NVIDIA L4 (22 GB), 48 vCPU, 189 GB RAM. Mỗi phiên chạy 12 worker (3 mỗi GPU, vì RANSAC và PnP chạy trên CPU). Stage-in đọc trước 11 246 ảnh (5.6 GB) trong 20 s.

Bài học mới:

1. **Kaggle từ chối script lớn hơn khoảng 1 MB** (HTTP 400). Payload lớn phải đưa lên một dataset riêng (`build.py --payload-dataset`); script chỉ còn khoảng 20 KB.
2. **Mount dataset ảnh rất lớn làm chậm khởi động phiên.** Phiên k09 gắn CMU (178 GB) và RobotCar (22 GB) nên chậm khoảng 17 phút trước khi launcher chạy. Phiên k11 chỉ chậm khoảng 1 phút. Vì vậy chỉ gắn những dataset thật sự cần cho phiên đó.
3. **Smoke test trên T4 có thể kẹt hàng đợi hơn 25 phút**, trong khi L4 được cấp sau khoảng 4 phút. Từ nay smoke chạy thẳng trên L4 với tập con nhỏ (`build.py --smoke`, khoảng 0.5 GPU-giờ).
4. **Việc chỉ dùng CPU (HMM, baseline, đánh giá) đưa sang phiên CPU Kaggle** của 14 tài khoản không dùng GPU (`kaggle/cpu/build_cpu.py`, mỗi job có registry riêng; merge bằng `research/merge_remote_runs.py`). Cách này không tốn quota GPU và không bị ảnh hưởng khi container cục bộ khởi động lại.
5. **Việc một tiến trình** (k12 SeqVLAD, k13 trích descriptor dataset nhỏ) đặt trên T4. Đặt lên L4 x4 thì 3 GPU ngồi không mà quota vẫn bị trừ cho cả 4.

## 12. Trích xuất descriptor đa GPU trên L4 x4 (`task_extract.py`, cập nhật 29/11/2026) [S]

Đây là bản thay thế cho các notebook trích xuất một tiến trình (nb15, nb16, k02–k04, k13, `build_a33.py`). Nó chạy trên chính launcher và worker của mục 11, nên giữ được hàng đợi file, heartbeat, respawn và merge có kiểm tra phủ.

- **Task, part, unit.** Mỗi task là một dataset. Mỗi part là một danh sách ảnh và ra đúng một file `dump/<model>/<tag>.npy`. Mỗi unit là 768 ảnh liên tiếp của một part, nên 4 GPU × WPG worker cùng nhận việc.
- **Decode một lần, mọi model dùng chung.** Mỗi ảnh chỉ được giải mã một lần: giữ tỉ lệ khung, cạnh dài 640 px, bội của 16. Với dataset nhiều kích cỡ camera như MSLS thì dùng `decode_size` cố định. Sau đó mọi model ăn cùng một batch uint8, mỗi model resize trên GPU về input chính thức của nó:
    - NetVLAD và CosPlace: kích thước native (sửa A33 ngay từ cấu trúc).
    - SALAD, MegaLoc, DINOv2: 322².
    - MixVPR: 320².
- **Precision (làm trước, vì phép dò batch chạy ở precision đã chọn).** Ở unit đầu tiên, mỗi worker lấy 16 ảnh thật và chạy từng model ở cả FP32 lẫn BF16. BF16 chỉ được giữ khi đạt **cả hai** điều kiện:
    - cosine nhỏ nhất ≥ 0.999;
    - láng giềng gần nhất của mọi ảnh trong batch không đổi.

    NetVLAD luôn chạy FP32, giống dump gốc. Trên CPU, mọi model chạy FP32. Kết quả ghi vào manifest (`checks.<task>.precision`).
- **Batch: dò tự động** (`_probe_batch`), mỗi worker một lần cho mỗi cặp (kích thước giải mã, bộ model):
    - thử bs = 8, 16, 32, … tới `EXTRACT_BS_CAP` (mặc định 1024) trên batch uint8 ngẫu nhiên đúng kích thước thật, chạy **toàn bộ model của task**;
    - dừng khi OOM, hoặc khi bộ nhớ đỉnh (`max_memory_reserved`, đã gồm trọng số model) vượt phần VRAM của worker: `(1 − EXTRACT_HEADROOM) × VRAM / WPG` (mặc định headroom 10 %);
    - chọn **bs nhỏ nhất đạt ≥ 97 % ảnh/s cao nhất** (`choose_batch`).

    Bảng {bs → ảnh/s, GB đỉnh} được ghi vào manifest (`checks.<task>.batch_probe`), làm bằng chứng cho batch đã chọn.
- **An toàn OOM.** Nếu một batch thật vẫn OOM, `_forward_safe` chia đôi batch và chạy lại (đệ quy) thay vì làm hỏng cả unit. Batch cho các unit sau giảm một nửa. Số lần chia ghi ở `oom_splits`.
- **Kiểm tra khi merge.** Mỗi hàng phải phủ đúng một lần, hữu hạn, và có chuẩn L2 = 1 ± 0.01 (`max_norm_dev`). Part nào lỗi thì **không ghi** file `.npy`.
- **Căn hàng với dump cũ.** `build_extract.py <out.json> <dataset> <models>` lấy danh sách ảnh từ chính các file meta của feature bank. Nhờ vậy hàng của dump mới khớp hàng của dump cũ ngay từ cấu trúc. Dataset hỗ trợ: msls-cph, msls-sf, rc, cmu, nord, 4s1–3, newds.
- **Build phiên.** Dùng `build.py <out> <owner/slug> l4 <run_id> --wpg 2 --ds <ảnh>,<weights> --payload-dataset <owner/slug> extract:<json>`. Ví dụ đã build thử (không push) ngày 29/11: RobotCar 8 860 ảnh × 6 model, `run.py` 23 KB, metadata L4 đúng. Lệnh đầy đủ ở mục 13.6.
- **Test cục bộ.** `python3 kaggle/l4x4/test_extract_local.py` chạy trên CPU với CNN giả. Test kiểm tra:
    - key depth 2 và lấy số khung;
    - ảnh nhiều kích cỡ;
    - thứ tự hàng;
    - phủ đủ, không thiếu và không trùng;
    - kết quả 3 worker (dò batch bật cưỡng bức trên CPU) bằng kết quả 1 worker (luật dự phòng);
    - `choose_batch` chọn đúng;
    - mô hình giả OOM khi batch > 3 vẫn cho kết quả đúng nhờ chia đôi batch.

    Kết quả: **PASSED** (29/11).
- **Chưa chạy trên GPU.** Theo yêu cầu dừng, chưa đẩy phiên GPU nào cho đường ống này. Khi cần, chạy smoke (`--smoke`, 32 ảnh mỗi part) trên L4 trước.
- **Sửa bài học 5 của mục 11.** Việc trích xuất nay không còn là "việc một tiến trình", nên chạy trên L4 x4. Chỉ k12 (SeqVLAD, chuỗi tuần tự) vẫn ở T4.

---

## 13. Playbook: chạy nhanh nhất trên L4 x4 (quy trình từng bước, khớp code thật)

### 13.1. Thứ tự ưu tiên khi tối ưu tốc độ

Thời gian wall của một phiên được tính như sau:

```
wall ≈ T_queue (chờ cấp máy) + T_mount (gắn dataset) + T_stage (đọc trước ảnh + trọng số) + T_load (nạp model)
       + Σ cost_unit / (NW × hệ số tăng tốc) + T_tail (unit cuối) + T_merge
```

Theo kinh nghiệm đã đo, nên tối ưu **theo đúng thứ tự dưới đây**. Tăng batch là việc làm sau cùng:

| # | Thành phần | Đã đo [V] | Cách giảm |
|---|---|---|---|
| 1 | T_mount | 1 phút (k11) đến **17 phút** (k09, gắn CMU 178 GB + RobotCar 22 GB) | Chỉ gắn dataset thật sự cần; tách dataset lớn ra phiên riêng (R10) |
| 2 | T_queue | L4 khoảng 4 phút; T4 có lúc hơn 25 phút | Smoke chạy thẳng trên L4 (R9); dùng `monitor.py` để tự đẩy lại |
| 3 | T_stage + T_load | 11 246 ảnh (5.6 GB) đọc trước trong 20 s; nếu không đọc trước trọng số thì mỗi worker mất khoảng 490 s [R] | Launcher đã đọc trước ảnh và trọng số một lần; model nạp một lần mỗi worker |
| 4 | Giữ đủ NW worker bận | GPU dùng 72–75 % (k11), 81–84 % (k09) | Hàng đợi LPT, nhiều unit nhỏ, WPG > 1 cho việc có phần CPU |
| 5 | T_tail | khoảng 1 unit | Số unit ≥ 10 × NW; unit 1–3 phút |
| 6 | Nuôi GPU đủ dữ liệu | — | `CV_THREADS`; P2/P3 nếu GPU dưới 70 % |
| 7 | Batch, precision | — | Dò tự động (đã cài); BF16 có kiểm tra |

### 13.2. Chia việc lên cả 4 GPU

- **Quy tắc:** mỗi GPU chạy các tiến trình độc lập. Mọi tiến trình lấy unit từ **một hàng đợi chung**, xếp theo LPT (unit đắt nhất trước). Không dùng `DataParallel`/DDP cho suy luận (mục 3).
- **Chọn WPG** (số worker mỗi GPU, `build.py --wpg`):

| Loại việc | WPG | Lý do |
|---|---|---|
| Trích descriptor (`extract`) | **2** [H, cần đo] | Worker này giải mã ảnh trong khi worker kia tính; mỗi worker được khoảng 9.9 GB VRAM (0.9 × 22 / 2), đủ cho 6 model ở 480×640 nhờ phép dò batch |
| 6DoF (`k11`), hình học (`k09`) | **3** [V] | RANSAC/PnP chạy trên CPU; 3 worker mỗi GPU giữ GPU bận 72–84 % |
| Việc một tiến trình (k12 SeqVLAD) | — | Đặt trên T4; đặt lên L4 x4 thì 3 GPU ngồi không |

- **Kích thước unit:** tổng số unit nên ≥ 10 × NW, để đuôi ngắn (đuôi khoảng 1 unit). Mỗi unit nên 1–3 phút GPU.
    - Trích xuất: mặc định 768 ảnh mỗi unit (`unit_imgs` trong cfg).
    - Ví dụ RobotCar 8 860 ảnh → 13 unit. Với 8 worker như vậy là **quá ít**: nên đặt `unit_imgs = 256` (36 unit), hoặc gộp nhiều dataset vào một phiên.
- **Gộp nhiều task vào một phiên:** nhiều dataset và nhiều model trong cùng hàng đợi giúp lấp chỗ trống và trả chi phí khởi động một lần. `build.py` nhận nhiều `extract:<json>` trong cùng một lệnh.
- **Ưu tiên task đã nạp:** `claim_next(prefer=…)` giúp worker không nạp lại model khi đổi task.

### 13.3. "Dùng hết 96 GB VRAM": hiểu đúng và làm đúng

- 96 GB là **4 GPU riêng, mỗi GPU 24 GB (khoảng 22 GB dùng được)**, nối qua PCIe, không có NVLink. Không batch nào trải lên 96 GB khi suy luận.
- Bốn tiến trình độc lập, mỗi tiến trình một batch, **chính là** batch × 4, và không mất phí đồng bộ.
- Trong một GPU, VRAM nên được dùng theo thứ tự:
    1. chứa **nhiều model cùng lúc**, để một batch giải mã phục vụ 6 model;
    2. chứa **WPG worker**, để giải mã và tính toán chồng lên nhau;
    3. **batch đủ để bão hoà throughput.**
- Lý do chọn batch **nhỏ nhất đạt 97 % đỉnh**, không chọn batch lớn nhất vừa VRAM:
    - qua điểm bão hoà, ảnh/s không tăng thêm;
    - rủi ro OOM tăng;
    - đuôi của unit dài hơn;
    - phần VRAM dư được nhường cho worker thứ hai.
- Phép dò dùng `max_memory_reserved`, nên đã tính cả trọng số model và phân mảnh. Ngân sách là `0.9 × VRAM / WPG`.
- Điều chỉnh qua biến môi trường của kernel:
    - `EXTRACT_HEADROOM` (mặc định 0.10);
    - `EXTRACT_BS_CAP` (mặc định 1024).

### 13.4. Vòng tinh chỉnh: đo → đọc manifest → sửa (mỗi vòng là một phiên smoke)

Sau mỗi phiên, đọc các mục sau:
- `manifest.json`: `gpus`, `workers`, `wpg`, `gpu_util_mean`, `t4_equiv_min`, `wall_min`, `events`, `checks.<task>`;
- trong `checks.<task>`: `batch_probe`, `precision`, `img_per_s_median`, `oom_splits`, `max_norm_dev`;
- `unit_walls.csv`;
- `gpu_util.csv`.

| Triệu chứng | Nguyên nhân thường gặp | Sửa |
|---|---|---|
| `gpu_util_mean` < 70 % và `img_per_s_median` thấp | GPU đói dữ liệu (giải mã ảnh trên CPU) | Tăng `CV_THREADS` (giảm WPG); cài P2 (nvJPEG) cho JPEG; P3 (cache RAM) khi nhiều model hoặc nhiều lượt |
| GPU bận nhưng ảnh/s thấp | Model chạy FP32 vì BF16 trượt kiểm tra; input quá lớn | Xem `checks.precision`; đúng là phải FP32 thì chấp nhận (NetVLAD) |
| Util cao lúc đầu, cuối phiên tụt về 1 GPU | Đuôi dài: unit to hoặc quá ít unit | Giảm `unit_imgs`; gộp thêm task |
| `oom_splits` > 0 | Bộ nhớ thật lớn hơn lúc dò (ảnh lỗi, phân mảnh) | Tăng `EXTRACT_HEADROOM` lên 0.2; giảm `EXTRACT_BS_CAP` |
| `batch_probe.rule = nothing_fits` | WPG quá lớn cho bộ model | Giảm WPG xuống 1 |
| `events: tier_mismatch` | Không được cấp đủ 4 GPU | Code tự thích nghi; kiểm tra grant hoặc tài khoản |
| `events: low_resolve` / `slug_fallback` | Không tìm thấy ảnh trong `/kaggle/input` | Sửa `slug` / `path_filter` / `key_depth` trong cfg (`build_extract.py`) |
| QUEUED lâu | Hàng đợi Kaggle | `monitor.py` tự xoá và đẩy lại; đổi tài khoản trong danh sách |
| Khởi động chậm hơn 10 phút | Gắn dataset quá lớn | Bớt `--ds` |

### 13.5. Ước lượng trước khi đẩy (bắt buộc, mục 9.6)

```
NW            = 4 × WPG
speed (đo)    = Σ t4_est_unit / wall_launcher             # k11: 143.5 / 9.98 ≈ 14.4 ; k09: 86.9 / 8.45 ≈ 10.3  [V]
wall_estimate = T_mount + 2 phút + (Σ t4_est_unit / speed) × 1.3                  # biên an toàn 30 %
GPU-giờ       = 4 × wall_estimate                                                 # hạn mức 30 GPU-giờ/tuần/tài khoản [R]
```

- Với việc trích xuất, `cost` của unit là ước lượng thô theo T4: `0.02 s × ảnh × số model`.
- Sau smoke đầu tiên, thay bằng `img_per_s_median` đo thật:
    `wall_compute ≈ tổng ảnh / (NW × img_per_s_median)`.

### 13.6. Lệnh mẫu đầy đủ (trích descriptor; chỉ chạy khi người dùng cho phép dùng GPU)

```bash
# 1. Danh sách ảnh, căn hàng với feature bank (HMMLOC_FB trỏ tới feature bank đã tải)
python3 kaggle/l4x4/build_extract.py $SP/x_rc.json rc netvlad,cosplace,salad,megaloc,mixvpr,dinov2
python3 kaggle/l4x4/build_extract.py $SP/x_cmu.json cmu netvlad,cosplace,salad,megaloc,mixvpr,dinov2
# (tuỳ chọn) unit nhỏ hơn để đuôi ngắn:
python3 -c "import json,sys;p=sys.argv[1];c=json.load(open(p));c['unit_imgs']=256;json.dump(c,open(p,'w'))" $SP/x_rc.json
# 2. SMOKE trên L4 (32 ảnh mỗi part): kiểm tra resolve, precision, batch_probe, util
python3 kaggle/l4x4/build.py $SP/k_smoke acc21/hmm-l4-extract-smoke l4 xsmoke --smoke --wpg 2 \
  --ds acc21/robotcar-seasons-v2,acc21/extended-cmu-seasons,acc21/vpr-descriptor-weights,acc21/bundle \
  extract:$SP/x_rc.json extract:$SP/x_cmu.json
$SP/kag.sh acc21 kernels push -p $SP/k_smoke
# 3. Theo dõi từ ngoài (một tiến trình duy nhất)
python3 kaggle/l4x4/monitor.py $SP/jobs_smoke.json $SP/kag.sh
# 4. Đọc manifest.json (mục 13.4), sửa tham số, rồi build bản đầy đủ (bỏ --smoke; payload lớn hơn ~1 MB thì thêm --payload-dataset)
# 5. Tải output, chép dump/<model>/<tag>.npy vào $HMMLOC_FB/<thư mục FB>/dump/, kiểm meta và R@1 ảnh đơn trước khi chạy HMM
```

- Model nào cần dataset trọng số nào:
    - `vpr-descriptor-weights` (có `vpr_extra.py`) cho NetVLAD, CosPlace, MixVPR, MegaLoc;
    - `bundle` (có `checkpoints/` và `sources/`) cho SALAD, DINOv2.
- Slug dataset ảnh: xem `research/DATASETS.md`.

### 13.7. Mã giả đầu–cuối (đúng với code hiện tại)

```python
# ---------- tiến trình cha (launcher.main) ----------
probe GPUs (NG, VRAM), vCPU, RAM;  WPG = min(wpg, vCPU // (3*NG));  NW = NG*WPG
index = walk(/kaggle/input) -> {task: {key: path}}  (task.key / task.accept; retry without slug if < 50 %)
pre-read weight files (16 threads) and every indexed image (32 threads) into the page cache
units = concat(task.make_units(cfg)) sorted by -cost (LPT);  enqueue(units)
for i in range(NW): Popen(worker.py, CUDA_VISIBLE_DEVICES=i % NG, WPG, CV_THREADS=vCPU//NW-1, expandable_segments)
loop every 5 s:
    dead worker  -> reclaim its units, respawn (≤ 2 times)
    silent > 900 s -> kill (then reclaimed)
    every 60 s: print todo/run/done + per-GPU util/VRAM;  nvidia-smi sampled every 30 s -> gpu_util.csv
merge: for each task: task.merge(parts) -> files + checks;  manifest.json (+ sha256), unit_walls.csv

# ---------- worker (một GPU, chỉ thấy cuda:0) ----------
while unit := claim_next(prefer = tasks already prepared):
    st = prepare(task) once  (models built once per worker, shared by all tasks)
    run_unit(st, unit):
        size = decode size (fixed for mixed-size datasets, else long side 640, multiple of 16)
        if new model: precision = BF16 iff min_cos >= 0.999 and NN agree on 16 real images (NetVLAD: FP32)
        if new (size, models): bs = smallest bs with ips >= 0.97*max over {8,16,32,...} that fits 0.9*VRAM/WPG
        for uint8 batch in DataLoader(paths, size, bs, CV_THREADS workers):     # decode ONCE
            for model: x = gpu_resize_normalise(batch, model.input) ; y = L2(model(x)) in its precision
            on CUDA OOM: split batch in two, retry; later units use bs/2
        save parts/<uid>.npz ; return {img_per_s, batch, probe table, precision, oom_splits}
    mark_done(unit)
```

### 13.8. Kinh nghiệm đã trả giá (đều đã xảy ra; chi tiết ở `ENGINEERING_LESSONS.md` R1–R17)

1. **Xin `NvidiaL4` mà không gắn competition grant** thì âm thầm nhận T4 (k07). Phải có `competition_sources: ["gemma-4-developer-agent"]`, và cell đầu in "requested vs actual".
2. **Script lớn hơn khoảng 1 MB bị Kaggle từ chối** (HTTP 400). Payload đưa lên dataset (`--payload-dataset`) (R5).
3. **Upload dataset bằng symlink cho ra zip rỗng.** Dùng hardlink `cp -al` (R6).
4. **Gắn dataset khổng lồ** làm phiên chậm 17 phút trước khi code chạy (R10).
5. **Đổi độ phân giải mà giữ batch** gây OOM ở 5/8 kernel T4 (R16). Đây là lý do có phép dò batch tự động và cơ chế chia đôi khi OOM.
6. **Dùng chung một kích thước input cho mọi model** làm NetVLAD/CosPlace thấp hơn công bố 4–7 điểm (A33). Mỗi model phải dùng input chính thức của repo gốc (A28: JIST phải là 480×640).
7. **OpenCV ném lỗi trên cặp suy biến** làm chết cả chunk (A29). Mọi RANSAC/PnP bọc try/except, unit lỗi trả về hàng đợi (R3).
8. **Hai job bộ nhớ lớn trong một phiên** bị OOM kill (R15). Ở L4 x4, RAM 188 GB chia cho NW worker. Cache feature phải có giới hạn (`fc_cap` tự tính theo VRAM / WPG).
9. **Monitor phát lại sự kiện cũ; poll Kaggle quá dày** bị chặn. Một monitor duy nhất, mỗi job một lệnh status mỗi phút, đánh dấu `.merged` (R14).
10. **Chờ bằng `pgrep -f` khớp chính dòng lệnh của nó** thì chờ mãi (R17).

### 13.9. Những gì CHƯA đo, cần đo ở phiên smoke L4 đầu tiên của đường ống trích xuất [H]

- Ảnh/s thật của từng model trên L4, bs được chọn, GB đỉnh (`batch_probe`). Hiện chỉ có số đo CPU giả lập.
- So sánh WPG = 1 với WPG = 2 cho trích xuất. Đề xuất: hai task giống nhau trong hai phiên smoke ngắn, mỗi phiên khoảng 0.3 GPU-giờ.
- Tỉ lệ BF16 qua kiểm tra (dự kiến: SALAD, MegaLoc, DINOv2, MixVPR, CosPlace qua; NetVLAD giữ FP32).
- Util trung bình của GPU. Dưới 70 % thì làm P2/P3 trước khi chạy đầy đủ.
- Ghi kết quả vào mục 11 (bảng) và registry, rồi sửa các dòng [H] ở mục 13.2 thành [V].
