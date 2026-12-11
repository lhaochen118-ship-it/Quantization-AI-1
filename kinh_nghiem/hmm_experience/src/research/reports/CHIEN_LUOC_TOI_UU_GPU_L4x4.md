# Chiến lược tối ưu GPU L4 x4 — bản chuẩn

*Dự án HMM-Core Localization. Nhánh `hmm-core-localization`. Phiên bản 3, ngày 29/11/2026.*

*Tài liệu này **thay thế phần "cách làm"** của `HUONG_DAN_L4x4.md`. Tài liệu cũ vẫn giữ để tra cứu lịch sử, metadata và kết quả đo (mục 11).*

*Mọi đoạn code Python có ghi "trích tự động từ code thật" được sinh từ `kaggle/l4x4/` bởi `research/reports/l4x4_strategy/build_doc.py`. Code trong tài liệu luôn đúng với code chạy. Muốn sửa code mẫu thì sửa code thật, rồi chạy lại script.*

*Mức bằng chứng: [V] đo trên GPU thật của dự án; [S] cài đặt và test trên CPU, chưa đo GPU; [R] ghi chép từ nhánh `hmm-2nd-idea`; [L] thông số hoặc tài liệu; [H] ước lượng.*

---

# PHẦN A — ĐỌC TRƯỚC

## A1. Mục tiêu

Giảm **thời gian wall** và **GPU-giờ** của mọi việc GPU trong dự án xuống tối thiểu, với ràng buộc cứng: **không thay đổi kết quả số**.

Mỗi tối ưu trong tài liệu thuộc một trong hai loại:

- **chính xác tuyệt đối**: cùng phép tính, chỉ đổi cách tổ chức;
- **có cổng kiểm tra**: chỉ bật khi một phép so sánh với FP32 thật trên ảnh thật đạt ngưỡng; nếu không đạt thì tự lùi về cách an toàn.

## A2. Mười nguyên tắc bất biến

| # | Nguyên tắc | Vì sao |
|---|---|---|
| 1 | **Tối ưu theo thứ tự tầng** (A3): nền tảng, rồi lập lịch, rồi I/O, rồi giải mã, rồi tính toán. Batch là thứ tối ưu **sau cùng** | Phiên k09 mất 17 phút gắn dataset trong khi toàn bộ tính toán chỉ 8.45 phút [V]. Batch không cứu được việc đó |
| 2 | **4 GPU = 4 máy độc lập.** Mỗi GPU chạy tiến trình riêng, tất cả lấy việc từ một hàng đợi chung. Không DDP, không `DataParallel` cho suy luận | Không có NVLink; suy luận không cần đồng bộ gradient |
| 3 | **Mọi thứ đắt chỉ làm một lần:** gắn dataset, đọc trọng số, nạp model, giải mã ảnh, chép CPU→GPU, resize cho cùng một input | Mỗi lần lặp lại nhân với 4 × WPG worker |
| 4 | **GPU không bao giờ chờ:** giải mã trước 3 batch, chép bất đồng bộ, không đồng bộ GPU→CPU trong vòng lặp | GPU chờ CPU là lãng phí thuần |
| 5 | **Batch được đo, không đoán:** chọn batch nhỏ nhất đạt ≥ 97 % throughput đỉnh, trong phần VRAM của worker | Qua điểm bão hoà, tốc độ không tăng mà OOM và đuôi tăng |
| 6 | **Precision được kiểm, không giả định:** BF16, rồi TF32, rồi FP32; chỉ nhận chế độ nhanh hơn khi khớp FP32 thật | Mặc định PyTorch bật TF32 cho conv: "FP32" trên L4 không phải FP32 thật |
| 7 | **Kết quả không phụ thuộc cách chia việc:** cùng ảnh cho cùng vector, dù 1 hay 12 worker, unit 5 hay 768 ảnh | Có test tự động (C8) |
| 8 | **Không bao giờ chết cả unit vì một lỗi nhỏ:** OOM thì chia đôi batch; ảnh lỗi thì thay ảnh đen và đếm; worker chết thì trả việc về hàng đợi | Một lỗi không được làm mất cả phiên |
| 9 | **Smoke trên đúng phần cứng đích trước khi chạy đầy đủ**, rồi đọc manifest và sửa theo bảng C3 | T4 smoke từng kẹt hàng đợi hơn 25 phút; L4 cấp sau khoảng 4 phút [V] |
| 10 | **HMM và mọi việc chỉ cần CPU không chạy trên L4 x4** | Một giờ L4 x4 tốn 4 GPU-giờ hạn mức [R]. Dùng 14 tài khoản CPU |

## A3. Bản đồ tầng

```
T0  Có nên dùng L4 x4?            -> chọn đúng phần cứng, ước lượng ngân sách
T1  Nền tảng Kaggle                -> metadata, grant, tài khoản, payload, dataset gắn kèm
T2  Kiến trúc phiên                -> 1 launcher + NG×WPG worker, 7 giai đoạn S0–S6
T3  Lập lịch                       -> hàng đợi file, LPT, kích thước unit, WPG, đuôi, respawn
T4  I/O                            -> gắn tối thiểu, chỉ mục, đọc trước ảnh + trọng số
T5  Giải mã & tiền xử lý           -> giải mã 1 lần, luồng bền, 1 lần H2D, 1 resize/kích thước, đệm batch cuối
T6  Tính toán GPU                  -> thang precision, dò batch, cudnn.benchmark, đệm trên GPU, chia đôi khi OOM
T7  Phần CPU trong phiên GPU       -> matching/PnP: ống 3 tầng, WPG=3, cache feature
T8  Đầu ra & merge                 -> part nguyên tử, kiểm phủ, kiểm L2, SHA-256, manifest
T9  Vận hành                       -> monitor duy nhất, đẩy lại, tải chọn lọc, cài vào feature bank, kiểm R@1
T10 Bảo toàn độ chính xác          -> mỗi tối ưu đi kèm một bằng chứng không đổi kết quả
```

## A4. Phần cứng thật của một phiên L4 x4 [V]

Đo ngày 28/11/2026 trên `acc21/hmm-l4-k11` và `acc25/hmm-l4-k09`:

| Thành phần | Giá trị | Hệ quả |
|---|---|---|
| GPU | 4 × NVIDIA L4, mỗi GPU khoảng 22 GB dùng được | "96 GB" là 4 vùng nhớ riêng, không gộp được khi suy luận |
| Tính toán | BF16/FP16 khoảng 121 TFLOPS dense mỗi GPU, có BF16 và TF32 (Ada, sm_89) [L] | Thang precision BF16 → TF32 → FP32 |
| Băng thông VRAM | khoảng 300 GB/s [L] | Model nhỏ bị giới hạn bởi băng thông và input, không phải FLOPS |
| Kết nối giữa GPU | PCIe, không NVLink [L] | Không all-reduce, không model-parallel |
| CPU / RAM | 48 vCPU, 189 GB RAM [V] | Đủ để giải mã ảnh cho 4 GPU nếu giải mã song song |
| Đọc trước | 11 246 ảnh, 5.6 GB, trong 20 s với 32 luồng [V] | Sau khi đọc trước, I/O không còn là nút thắt |
| Hạn mức | 30 GPU-giờ/tuần/tài khoản; L4 x4 tính 4 GPU-giờ cho mỗi giờ wall [R] | Khoảng 7.5 giờ wall L4 x4 mỗi tuần mỗi tài khoản |

---

# PHẦN B — CÁC TẦNG TỐI ƯU

## T0. Có nên dùng L4 x4?

**Cây quyết định:**

```
Việc có cần GPU không?            (HMM, baseline, thống kê: KHÔNG)  -> phiên CPU Kaggle (14 tài khoản × 5 phiên)
  └─ có: việc chia được thành ≥ 4 phần độc lập?   KHÔNG (một tiến trình tuần tự, vd k12 SeqVLAD)  -> T4
       └─ có: tổng việc ≥ khoảng 40 phút tương đương T4?   KHÔNG -> T4 (khởi động L4 x4 không đáng)
            └─ có: L4 x4 (một phiên gộp được càng nhiều task càng tốt)
```

**Ước lượng bắt buộc trước khi đẩy:**

```
speed_L4x4    ≈ 10–14 × một T4      (k09: 86.9 T4-phút / 8.45 phút = 10.3 ; k11: 143.5 / 9.98 = 14.4)  [V]
wall_estimate = T_mount + 2 phút + (Σ T4-phút / speed) × 1.3
GPU-giờ       = 4 × wall_estimate   (so với hạn mức còn lại của tài khoản)
```

- Lợi ích chính của L4 x4 là **wall-clock và số lần đẩy kernel**, không phải tiết kiệm GPU-giờ.
- Một phiên L4 x4 10 phút tốn 0.67 GPU-giờ. Cùng việc đó chạy trên T4 mất khoảng 2.4 giờ.

## T1. Nền tảng Kaggle

| Quy tắc | Cách làm | Lỗi nếu bỏ qua |
|---|---|---|
| Xin đúng L4 x4 | `machine_shape: "NvidiaL4"` **và** `competition_sources: ["gemma-4-developer-agent"]` (người dùng xác nhận được phép, 28/11) | Âm thầm bị hạ xuống T4 (k07) [V] |
| Chỉ 5 tài khoản GPU | acc21, acc25, acc30, acc22, acc11 (D13) | Vi phạm chỉ đạo của người dùng |
| Script nhỏ | Payload lớn hơn khoảng 1 MB đưa vào dataset (`build.py --payload-dataset`) | HTTP 400 khi push (A31) |
| Gắn ít dataset nhất có thể | Chỉ gắn ảnh và trọng số của task trong phiên | Khởi động chậm 17 phút (k09) [V] |
| Dataset upload bằng hardlink | `cp -al`, không symlink; kiểm size sau upload | Zip rỗng 22 B (R6) |
| Một monitor duy nhất | `monitor.py` (1 lệnh status mỗi job mỗi phút) | API chặn theo IP; sự kiện lặp |
| Token | `kag.sh` đọc từ `secrets/accounts.tsv` (chmod 600) | Lộ token |

**Metadata mẫu do `build.py` sinh ra** (build thử ngày 29/11, không push):

```json
{"id": "acc21/hmm-l4-extract-rc", "code_file": "run.py", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": false,
 "dataset_sources": ["acc21/robotcar-seasons-v2", "acc21/vpr-descriptor-weights", "acc21/bundle"],
 "competition_sources": ["gemma-4-developer-agent"], "machine_shape": "NvidiaL4"}
```

## T2. Kiến trúc phiên

```
run.py (script Kaggle, ~20 KB)  -> ghi launcher/worker/common/task_*.py ra /kaggle/tmp/hmmjob -> launcher.main()
launcher (tiến trình cha, CPU)
  S0 dò phần cứng: NG, VRAM, vCPU, RAM; ghi "requested vs actual"; tự thích nghi nếu < 4 GPU
  S1 chỉ mục /kaggle/input -> {task: {key: path}}; đọc trước trọng số (16 luồng) + ảnh (32 luồng) vào page cache
  S2 units = Σ task.make_units(); sắp theo LPT (đắt trước); enqueue (file)
  S3 spawn NW = NG × WPG worker (subprocess, CUDA_VISIBLE_DEVICES = i mod NG)
  S4 giám sát 5 s/lần: worker chết -> thu hồi + respawn (≤ 2); im lặng > 900 s -> kill; 60 s in tiến độ; 30 s nvidia-smi
  S5 merge từng task (kiểm phủ, L2), manifest.json + SHA-256
  S6 gpu_util.csv, unit_walls.csv
worker (1 GPU, nhìn thấy cuda:0)
  prepare: nạp model 1 lần (dùng chung mọi task), luồng giải mã bền, precision/batch nhớ theo worker
  vòng lặp: claim_next(ưu tiên task đã nạp) -> run_unit -> mark_done
```

Lý do không dùng các cách khác:

| Cách | Vấn đề |
|---|---|
| `nn.DataParallel` | Một tiến trình, nghẽn GIL, GPU0 phải gánh scatter/gather |
| DDP / FSDP | Phí đồng bộ không cần thiết khi suy luận |
| Chia cứng 4 phần | GPU nhanh phải chờ GPU chậm; một phần lỗi thì mất cả |
| `multiprocessing` fork trong notebook | Không an toàn với CUDA; dùng `subprocess.Popen` |

## T3. Lập lịch

**Hàng đợi file:**

- Đường dẫn: `queue/todo/p<rank>__<task>__<uid>.json`.
- Nhận việc bằng `os.rename` nguyên tử, nên chỉ một worker thắng.
- Hoàn tất bằng ghi `parts/<uid>.json` (ghi tạm rồi `os.replace`), rồi `done/<uid>`.

```python
# kaggle/l4x4/common.py :: claim_next  (trích tự động từ code thật)
def claim_next(worker, prefer=()):
    """Claim the highest-priority unit, preferring tasks this worker already has loaded (cache locality)."""
    todo = os.path.join(Q, "todo")
    files = sorted(os.listdir(todo))
    files = [f for f in files if f.endswith(".json")]
    order = [f for f in files if task_of(f) in prefer] + [f for f in files if task_of(f) not in prefer]
    for f in order:
        dst = os.path.join(Q, "claimed", f"{worker}__{f}")
        try:
            os.rename(os.path.join(todo, f), dst)
        except FileNotFoundError:
            continue
        with open(dst) as h:
            return json.load(h), dst
    return None, None
```

**Kích thước unit (công thức):**

```
t_unit  = thời gian một unit trên một worker
overhead mỗi unit (claim + lưu + heartbeat) ≈ < 0.5 s  -> cần t_unit ≥ 30 s để overhead < 2 %
đuôi cuối phiên ≈ t_unit / 2 mỗi worker            -> cần t_unit ≤ 5 % × T_compute để đuôi < 2.5 %
=> 30 s ≤ t_unit ≤ 0.05 × T_compute ;  unit_imgs = t_unit × img_per_s_worker ;  số unit ≥ 10 × NW
```

Ví dụ: RobotCar 8 860 ảnh, NW = 8.

- Mặc định `unit_imgs = 768` cho ra 13 unit, **ít hơn 10 × 8 = 80**.
- Cách sửa: gộp thêm dataset vào cùng phiên (tốt nhất), hoặc đặt `unit_imgs = 256`.

**WPG (số worker mỗi GPU):**

| Việc | WPG | Căn cứ |
|---|---|---|
| Trích descriptor | 2 (đo lại ở smoke: so với 1) [H] | Hai worker chồng giải mã và tính toán; ngân sách VRAM mỗi worker = 0.9 × 22 / 2 ≈ 9.9 GB |
| 6DoF (k11), hình học (k09) | 3 [V] | RANSAC/PnP trên CPU; util 72–84 % |
| Launcher tự giới hạn | `WPG ≤ vCPU // (3·NG)` | Mỗi worker cần ≥ 3 vCPU |

**Thứ tự và cục bộ:**

- LPT đưa unit đắt nhất lên đầu, nên đuôi gồm các unit rẻ.
- `prefer` giúp worker không nạp lại model và cache khi đổi task.

**Khả năng chịu lỗi:**

- Worker chết: launcher thu hồi unit, respawn tối đa 2 lần mỗi slot.
- Unit lỗi: `release` thử lại tối đa 2 lần rồi đưa vào `failed/`.
- Worker treo quá 900 s không có heartbeat: bị kill.

## T4. I/O

| Bước | Cách làm | Số đo |
|---|---|---|
| Gắn dataset | Chỉ dataset của task; tách dataset khổng lồ ra phiên riêng | 1 phút so với 17 phút [V] |
| Chỉ mục | Một lần duyệt `/kaggle/input`, ánh xạ `key → path` theo `key()`/`accept()` của task. Nếu bộ lọc theo slug tìm được dưới 50 % thì tự duyệt lại không cần slug | `low_resolve` / `slug_fallback` ghi vào events |
| Đọc trước ảnh | 32 luồng, khối 16 MB, chỉ các ảnh có trong chỉ mục | 5.6 GB trong 20 s [V] |
| Đọc trước trọng số | 16 luồng, mọi `.pth/.pt/.ckpt/.bin/.safetensors/.pkl` dưới 4 GB (tối đa 200 file), **một lần ở tiến trình cha** | Nếu không làm: mỗi worker mất khoảng 490 s [R] |
| Hub cache | Chép checkpoint SuperPoint/LightGlue vào `~/.cache/torch/hub/checkpoints` một lần | Không làm thì `torch.hub` chép 1 MB/s mỗi worker [R] |
| Đầu ra | `/kaggle/working` (tối đa 20 GB); vài file `.npy` lớn, không hàng nghìn file nhỏ | Tải nhanh, không bị 429 |

## T5. Giải mã và tiền xử lý (chính xác tuyệt đối)

| # | Tối ưu | Tiết kiệm | Vì sao không đổi kết quả |
|---|---|---|---|
| 5.1 | **Giải mã mỗi ảnh một lần** rồi cho mọi model dùng chung | (số model − 1) × chi phí giải mã | Cùng mảng uint8 |
| 5.2 | **Một kích thước giải mã cho mỗi part** (cfg `decode_size`, hoặc ảnh đọc được đầu tiên của part: cạnh dài 640, bội 16) | — | Kết quả không phụ thuộc cách chia unit (sửa lỗi kích thước tính theo từng unit) |
| 5.3 | **Luồng giải mã bền** (`ThreadPoolExecutor`, `CV_THREADS` luồng mỗi worker; PIL nhả GIL khi giải mã và resize) | Không khởi động tiến trình DataLoader ở mỗi unit | Cùng thao tác PIL |
| 5.4 | **Giải mã trước `depth=3` batch**; ghép batch ở luồng phụ; pin memory | GPU không chờ CPU | — |
| 5.5 | **Đệm batch cuối bằng 0 đủ `bs`** rồi bỏ các hàng đệm | cudnn không phải autotune lại; mọi batch cùng shape | Model ở eval mode xử lý từng ảnh độc lập |
| 5.6 | **Một lần chép CPU→GPU cho mỗi batch** (uint8, `non_blocking`) | Ít hơn 4 lần byte so với float32; không chép lại cho từng model | Cùng dữ liệu |
| 5.7 | **Một lần resize cho mỗi kích thước input khác nhau** (SALAD, MegaLoc, DINOv2 dùng chung 322²) | 2/3 phép resize cho ba model này | Cùng hàm `_prep_dev` |
| 5.8 | Tensor mean/std tạo một lần mỗi thiết bị | Nhỏ | Cùng hằng số |

```python
# kaggle/l4x4/task_extract.py :: _decode_size  (trích tự động từ code thật)
def _decode_size(st, part, paths=None):
    """ONE decode size per PART (cfg decode_size, else the first readable image of the part: long side 640, multiple of
    16). Per part, not per unit, so the output never depends on how the part was cut into units."""
    if st.cfg.get("decode_size"): return tuple(st.cfg["decode_size"])
    key = (st.cfg["task_id"], part["tag"])
    if key not in st.sizes:
        from PIL import Image
        for k in part["items"]:
            p = st.idx.get(k)
            if not p: continue
            try:
                w, h = Image.open(p).size; break
            except Exception:
                continue
        else:
            w, h = 640, 480
        sc = DECODE_LONG / max(w, h)
        st.sizes[key] = (max(16, int(round(h * sc / 16)) * 16), max(16, int(round(w * sc / 16)) * 16))
    return st.sizes[key]
```

```python
# kaggle/l4x4/task_extract.py :: _batches  (trích tự động từ code thật)
def _batches(st, paths, size, bs, depth=3):
    """Ordered uint8 NCHW batches decoded by the persistent thread pool, `depth` batches ahead. The LAST batch is
    zero-padded to `bs` (eval-mode networks process images independently -> padded rows are dropped, outputs exact;
    every batch has the same shape, so cudnn.benchmark never re-tunes). Pinned on CUDA for async H2D.
    Yields (x_uint8 [bs,3,H,W], start_row, n_valid, n_unreadable)."""
    import torch
    from collections import deque
    pin = st.dev == "cuda"

    def assemble(fs, n):
        arr = np.zeros((bs, size[0], size[1], 3), np.uint8); bad = 0
        for r, f in enumerate(fs):
            a, ok = f.result(); arr[r] = a; bad += 1 - ok
        x = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()   # NHWC -> NCHW (one copy, in a helper thread)
        return (x.pin_memory() if pin else x), bad
    q = deque()
    for s0 in range(0, len(paths), bs):
        fs = [st.pool.submit(_decode, p, size) for p in paths[s0:s0 + bs]]
        q.append((s0, len(fs), st.asm.submit(assemble, fs, len(fs))))
        if len(q) > depth:
            s1, n1, fut = q.popleft(); x, bad = fut.result(); yield x, s1, n1, bad
    while q:
        s1, n1, fut = q.popleft(); x, bad = fut.result(); yield x, s1, n1, bad
```

```python
# kaggle/l4x4/task_extract.py :: _prep_dev  (trích tự động từ code thật)
def _prep_dev(xg, size):
    """uint8 batch already on the device -> float, bilinear-antialias resize to the model input, ImageNet norm."""
    import torch, torch.nn.functional as F
    dev = xg.device
    if dev not in _NORM:
        _NORM[dev] = (torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1),
                      torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1))
    m, s = _NORM[dev]; x = xg.float().div_(255)
    if size is not None and tuple(x.shape[-2:]) != tuple(size):
        x = F.interpolate(x, size=size, mode="bilinear", antialias=True, align_corners=False)
    return ((x - m) / s).contiguous()
```

**Input chính thức của từng model** (không được đổi, vì đã gây lỗi A28 và A33):

| Model | Input | Ghi chú |
|---|---|---|
| NetVLAD, CosPlace | kích thước giải mã gốc (cạnh dài 640, giữ tỉ lệ) | A33: đánh giá ở độ phân giải gốc |
| SALAD, MegaLoc, DINOv2 | 322 × 322 | |
| MixVPR | 320 × 320 | |
| JIST | 480 × 640 | A28 |
| Resize | bilinear, antialias, `align_corners=False`; chuẩn hoá ImageNet | |

## T6. Tính toán trên GPU

**6.1. Thang precision có cổng kiểm tra.**

- PyTorch mặc định **bật TF32 cho conv** (`cudnn.allow_tf32 = True`) trên Ampere/Ada. Vì vậy "FP32" trên L4 thực ra là TF32, còn trên T4 (không có TF32) là FP32 thật.
- Code đặt **FP32 thật làm mặc định** (`_set_mode("fp32")`).
- Với từng model, code thử lần lượt BF16, rồi TF32, rồi FP32 trên 16 ảnh thật. Chế độ nhanh nhất được nhận nếu đạt cả hai điều kiện:
  - cosine nhỏ nhất với FP32 thật ≥ 0.999;
  - láng giềng gần nhất của mọi ảnh trong batch không đổi.
- NetVLAD không thử BF16, nhưng vẫn được thử TF32.

```python
# kaggle/l4x4/task_extract.py :: _ensure_precision  (trích tự động từ code thật)
def _ensure_precision(st, xu8, models):
    """Fastest mode that is numerically equivalent to TRUE FP32 on real images, once per model per worker:
    ladder bf16 -> tf32 -> fp32; a mode is accepted iff min cosine >= 0.999 AND every image keeps its nearest
    neighbour. NetVLAD never tries bf16 (VLAD residual sums, as the original dumps). CPU -> fp32."""
    import torch, torch.nn.functional as F
    for n in models:
        if n in st.prec: continue
        sz = MODEL_SIZE.get(n) or tuple(xu8.shape[-2:])
        x = _prep(xu8, sz, st.dev); tried = []
        with torch.inference_mode():
            _set_mode("fp32"); y32 = F.normalize(st.models[n](x).float(), dim=1)
            chosen = ("fp32", 1.0, 1.0)
            if st.dev == "cuda":
                ladder = (["bf16"] if n not in BF16_EXCLUDE else []) + (["tf32"] if torch.cuda.get_device_capability()[0] >= 8 else [])
                for mode in ladder:
                    _set_mode(mode)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
                        y = F.normalize(st.models[n](x).float(), dim=1)
                    _set_mode("fp32"); c, nn = _agree(y32, y); tried.append([mode, round(c, 5), nn])
                    if c >= 0.999 and nn == 1.0:
                        chosen = (mode, c, nn); break
        st.prec[n] = chosen
        print(f"[{st.worker}] {n}: mode {chosen[0]} (tried {tried}, {len(x)} real images)", flush=True)
```

```python
# kaggle/l4x4/task_extract.py :: _run_models  (trích tự động từ code thật)
def _run_models(st, xu8, models):
    """ONE host->device copy per batch, ONE resize per distinct input size (SALAD/MegaLoc/DINOv2 share 322x322),
    each model in its own verified mode. Returns {model: float16 tensor ON THE DEVICE} (no per-model sync)."""
    import torch, torch.nn.functional as F
    xg = xu8.to(st.dev, non_blocking=True); cache = {}; out = {}
    for n in models:
        sz = MODEL_SIZE.get(n) or tuple(xg.shape[-2:])
        if sz not in cache: cache[sz] = _prep_dev(xg, sz)
        mode = st.prec[n][0] if n in st.prec else "fp32"; _set_mode(mode)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(mode == "bf16")):
            out[n] = F.normalize(st.models[n](cache[sz]).float(), dim=1).half()
    _set_mode("fp32")
    return out
```

**6.2. Dò batch tự động** cho mỗi worker, mỗi cặp (kích thước giải mã, bộ model):

- Thử bs = 8, 16, 32, … trên batch ngẫu nhiên đúng shape (throughput không phụ thuộc nội dung ảnh), chạy **toàn bộ model của task**.
- Dừng khi gặp một trong ba điều kiện:
  - OOM;
  - bộ nhớ đỉnh `max_memory_reserved` (đã gồm trọng số và phân mảnh) vượt `(1 − 0.10) × VRAM / WPG`;
  - một lần nhân đôi bs chỉ tăng tốc dưới 3 % (đã bão hoà, dừng sớm để đỡ tốn thời gian dò).
- Chọn **bs nhỏ nhất đạt ≥ 97 % đỉnh**.

```python
# kaggle/l4x4/task_extract.py :: choose_batch  (trích tự động từ code thật)
def choose_batch(table, sat=SAT):
    """table {bs: images/s} of the batches that FIT -> smallest bs with ips >= sat * max (pure, unit-tested)."""
    best = max(table.values())
    return min(b for b, v in table.items() if v >= sat * best)
```

```python
# kaggle/l4x4/task_extract.py :: _probe_batch  (trích tự động từ code thật)
def _probe_batch(st, size, models):
    """Measure images/s of ALL models of the task together for bs = 8, 16, 32, ... on a random uint8 batch of the decode
    size (throughput does not depend on pixel content); stop at OOM, when the peak reserved memory of this process
    exceeds its share (1-HEADROOM)*VRAM/WPG, or when a doubling gains < 3 % (saturated). Choose the smallest batch
    within 3 % of the best throughput."""
    import torch
    if st.dev == "cpu" and not os.environ.get("EXTRACT_PROBE_CPU"):
        return _fallback_bs(size), {"rule": "cpu_fallback"}
    wpg = max(1, int(os.environ.get("WPG", "1")))
    total = torch.cuda.get_device_properties(0).total_memory if st.dev == "cuda" else 64 * 2**30
    budget = (1 - HEADROOM) * total / wpg
    table, peaks, bs, stop = {}, {}, BS_START, "cap"
    cap = BS_CAP if st.dev == "cuda" else min(BS_CAP, 32)
    while bs <= cap:
        try:
            if st.dev == "cuda": torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            x = torch.randint(0, 256, (bs, 3, size[0], size[1]), dtype=torch.uint8, device=st.dev)
            with torch.inference_mode():
                _run_models(st, x, models)                                   # warm-up (cudnn autotune)
                if st.dev == "cuda": torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(2): _run_models(st, x, models)
                if st.dev == "cuda": torch.cuda.synchronize()
            ips = 2 * bs / (time.perf_counter() - t)
            peak = torch.cuda.max_memory_reserved() if st.dev == "cuda" else 0
            del x
            if peak > budget: stop = "memory_share"; break                   # does not fit this worker's share
            table[bs], peaks[bs] = round(ips, 1), round(peak / 2**30, 2)
            if bs // 2 in table and ips < GAIN_STOP * table[bs // 2]: stop = "saturated"; break
            bs *= 2
        except torch.cuda.OutOfMemoryError:
            stop = "oom"; break
    if st.dev == "cuda": torch.cuda.empty_cache()
    if not table:
        return BS_START // 2, {"rule": "nothing_fits", "budget_gb": round(budget / 2**30, 2)}
    b = choose_batch(table)
    info = {"rule": "probe", "ips": table, "peak_reserved_gb": peaks, "budget_gb": round(budget / 2**30, 2), "wpg": wpg,
            "stop": stop, "chosen": b}
    print(f"[{st.worker}] batch probe {size}: {table} img/s, peak GB {peaks}, budget {info['budget_gb']} GB, stop {stop} -> bs {b}", flush=True)
    return b, info
```

**6.3. Không đồng bộ trong vòng lặp:**

- Đầu ra của mọi batch được ghi vào bộ đệm FP16 **trên GPU**.
- Mỗi unit chỉ chép GPU→CPU một lần cho mỗi model, nên mỗi batch không phải chờ `.cpu()` 6 lần.

**6.4. OOM không làm hỏng unit:** batch bị chia đôi và chạy lại (đệ quy), các unit sau dùng bs/2.

```python
# kaggle/l4x4/task_extract.py :: _forward_safe  (trích tự động từ code thật)
def _forward_safe(st, xu8, models):
    """Forward every model; on CUDA OOM split the batch in two and retry (recursively), so one oversized batch never
    kills a unit. Returns ({model: float16 device tensor}, n_splits)."""
    import torch
    try:
        return _run_models(st, xu8, models), 0
    except torch.cuda.OutOfMemoryError:
        if xu8.shape[0] == 1: raise
        torch.cuda.empty_cache(); h = xu8.shape[0] // 2
        a, ka = _forward_safe(st, xu8[:h], models); b, kb = _forward_safe(st, xu8[h:], models)
        return {n: torch.cat([a[n], b[n]]) for n in models}, ka + kb + 1
```

```python
# kaggle/l4x4/task_extract.py :: run_unit  (trích tự động từ code thật)
def run_unit(st, unit, hb):
    import torch
    part = st.cfg["parts"][unit["part"]]; s, e = unit["rows"]
    paths = [st.idx.get(k) for k in part["items"][s:e]]
    missing = sum(p is None for p in paths); paths = [p or "" for p in paths]
    size = _decode_size(st, part); models = list(st.cfg["models"]); probe_info = None
    if any(n not in st.prec for n in models):                   # precision first (the probe runs in the chosen modes)
        xs, _, _, _ = next(_batches(st, paths[:16], size, min(16, len(paths))))
        _ensure_precision(st, xs, models)
    key = f"{size[0]}x{size[1]}|{','.join(models)}"
    if key not in st.bs:
        st.bs[key], probe_info = _probe_batch(st, size, models)
    bs = st.bs[key]; n = e - s
    out = {m: None for m in models}; bad = 0; splits = 0; t0 = time.time()
    with torch.inference_mode():
        for xu8, r0, nv, b_bad in _batches(st, paths, size, bs):
            bad += b_bad
            ys, k = _forward_safe(st, xu8, models); splits += k
            for m, y in ys.items():                              # stays on the device: no sync per batch / model
                if out[m] is None: out[m] = torch.empty((n, y.shape[1]), dtype=torch.float16, device=y.device)
                out[m][r0:r0 + nv] = y[:nv]
            hb(done=min(r0 + nv, n), total=n)
        out = {m: t.cpu().numpy() for m, t in out.items()}      # ONE device->host copy per model per unit
    if splits:                                                  # an OOM happened despite the probe: halve for next units
        st.bs[key] = max(1, bs // 2); print(f"[{st.worker}] OOM splits {splits} -> batch {st.bs[key]}", flush=True)
    for m, a in out.items():
        assert a is not None and np.isfinite(a.astype(np.float32)).all(), (unit["uid"], m)
    np.savez(os.path.join(st.job, "parts", unit["uid"] + ".npz"), **out)
    sec = time.time() - t0
    return {"rows": [s, e], "part": unit["part"], "unreadable": bad,
            "missing": missing, "size": list(size), "batch": bs, "oom_splits": splits, "probe": probe_info,
            "img_per_s": round(n / max(sec, 1e-6), 1),
            "precision": {m: [v[0], round(v[1], 5), v[2]] for m, v in st.prec.items()}, "sec": sec}
```

**6.5. Thiết lập khác:**

- `torch.backends.cudnn.benchmark = True`: shape cố định nhờ 5.5.
- `torch.inference_mode()`.
- `PYTORCH_CUDA_ALLOC_CONF = expandable_segments:True` (launcher đặt).
- Model nạp một lần mỗi worker.

## T7. Phần CPU trong phiên GPU (matching, 6DoF, hình học)

- **Ống 3 tầng** (k05/k11/k09):
  1. SuperPoint chạy một lần cho mỗi ảnh xuất hiện trong các cặp;
  2. LightGlue chia theo query, sắp theo LPT;
  3. RANSAC/PnP/MAGSAC trên CPU chạy song song.
- **WPG = 3:** khi một worker làm RANSAC trên CPU, worker khác dùng GPU. Đo được util 72–84 % [V].
- **Cache feature LRU** theo VRAM: `fc_cap = 0.55 × VRAM / WPG / 2.3 MB`, giới hạn trong [300, 6000] ảnh mỗi worker.
- **Unit theo query liên tiếp:** các query liền nhau dùng chung ứng viên, nên tỉ lệ trúng cache cao.
- **Mọi lời gọi OpenCV đều bọc try/except** (A29). Cặp suy biến cho 0 inlier, không làm chết chunk.

## T8. Đầu ra và merge

| Bước | Kiểm tra |
|---|---|
| Part | `parts/<uid>.npz` (bộ đệm) + `parts/<uid>.json`, ghi nguyên tử |
| Phủ | Mỗi hàng của mỗi part được phủ đúng 1 lần (`missing`, `dup`) |
| Giá trị | Hữu hạn (assert trong `run_unit`), chuẩn L2 = 1 ± 0.01 (`max_norm_dev`). Part lỗi thì **không ghi** file |
| Đầu ra | `dump/<model>/<tag>.npy` (FP16, đúng thứ tự item của part) + `extract_<task>.json` |
| Manifest | NG thật, workers, wpg, events, checks (`batch_probe`, `precision`, `img_per_s_median`, `oom_splits`), `gpu_util_mean`, `t4_equiv_min`, `wall_min`, SHA-256 |

## T9. Vận hành

1. **Đẩy:** `kag.sh <acc> kernels push -p <dir>`. Ghi `jobs.json` cho monitor.
2. **Theo dõi:** `monitor.py jobs.json kag.sh`. Nếu QUEUED quá 8 phút (L4), monitor xoá và đẩy lại, có thể sang tài khoản kế tiếp trong danh sách, tối đa 5 lần.
3. **Tải output:** khi COMPLETE, tải output một lần. Kernel ở trạng thái ERROR không dùng làm nguồn (R8).
4. **Cài và kiểm:**
   - chép `dump/<model>/<tag>.npy` vào `$HMMLOC_FB/<thư mục FB>/dump/`;
   - **kiểm meta khớp** với feature bank (cùng key, cùng thứ tự);
   - **kiểm R@1 ảnh đơn** so với số cũ hoặc số công bố (như A33, F24) **trước** khi chạy HMM.
5. **Ghi nhận:** ghi registry và cập nhật STATE/FINDINGS. Ghi bảng đo vào mục 11 của `HUONG_DAN_L4x4.md`.

## T10. Bảo toàn độ chính xác

| Tối ưu | Loại | Bằng chứng không đổi kết quả |
|---|---|---|
| Giải mã 1 lần, resize 1 lần mỗi kích thước, 1 lần H2D | chính xác | test so hàng với tính trực tiếp (`test_extract_local.py`, hàng 5 và 69) |
| Một kích thước giải mã mỗi part | chính xác (sửa lỗi) | test `x_mixed`: unit 16 so với unit 5 cho cùng kết quả |
| Đệm batch cuối | chính xác | test hàng 69 (nằm trong batch đệm) |
| Luồng giải mã thay tiến trình | chính xác | cùng thao tác PIL; test so hàng |
| Nhiều worker, hàng đợi động | chính xác | test: 3 worker = 1 worker |
| Bộ đệm trên GPU, chép 1 lần | chính xác | test so hàng |
| Chia đôi khi OOM | chính xác | test mô hình giả OOM: kết quả bằng tham chiếu |
| BF16 / TF32 | **có cổng** | `_ensure_precision`: cos ≥ 0.999 và NN không đổi so với FP32 thật; kết quả ghi trong manifest |
| Batch tự dò | chính xác (eval mode) | test: batch dò được và batch luật dự phòng cho cùng kết quả |
| Căn hàng với dump cũ | chính xác | `build_extract.py` lấy item từ meta của feature bank; kiểm meta sau khi tải |

---

# PHẦN C — THỰC HÀNH

## C1. Runbook 12 bước (trích descriptor)

1. Đọc T0: việc này có xứng với L4 x4 không? Ước lượng wall và GPU-giờ.
2. Chọn tài khoản GPU (D13), kiểm hạn mức còn lại.
3. `build_extract.py` cho mỗi dataset → `x_<ds>.json`. Gộp càng nhiều dataset vào một phiên càng tốt (T3).
4. Kiểm số unit ≥ 10 × NW. Nếu thiếu, đặt `unit_imgs` theo công thức T3.
5. `build.py ... --smoke --wpg 2 --ds <ảnh>,<trọng số> extract:...` (smoke: 32 ảnh mỗi part).
6. Đẩy smoke, theo dõi bằng `monitor.py`.
7. Đọc `manifest.json` theo bảng C3:
    - `precision` (chế độ mỗi model);
    - `batch_probe` (bs, GB);
    - `img_per_s_median`, `gpu_util_mean`, `events`.
8. Sửa tham số (WPG, `unit_imgs`, `EXTRACT_HEADROOM`, `CV_THREADS`, bớt dataset gắn kèm). Nếu util < 70 % vì CPU giải mã không kịp, xem C7.
9. Ước lượng lại wall bằng `img_per_s_median` thật: `tổng ảnh / (NW × img_per_s_median) × 1.3`.
10. Build bản đầy đủ (bỏ `--smoke`; nếu payload lớn hơn khoảng 1 MB thì thêm `--payload-dataset`), đẩy, theo dõi.
11. Tải output, cài vào feature bank, kiểm meta và R@1 ảnh đơn.
12. Ghi registry, cập nhật tài liệu (mục 11 hướng dẫn cũ, STATE, FINDINGS).

```bash
python3 kaggle/l4x4/build_extract.py $SP/x_rc.json  rc  netvlad,cosplace,salad,megaloc,mixvpr,dinov2
python3 kaggle/l4x4/build_extract.py $SP/x_cmu.json cmu netvlad,cosplace,salad,megaloc,mixvpr,dinov2
python3 kaggle/l4x4/build.py $SP/k_smoke acc21/hmm-l4-extract-smoke l4 xsmoke --smoke --wpg 2 \
  --ds acc21/robotcar-seasons-v2,acc21/extended-cmu-seasons,acc21/vpr-descriptor-weights,acc21/bundle \
  extract:$SP/x_rc.json extract:$SP/x_cmu.json
$SP/kag.sh acc21 kernels push -p $SP/k_smoke
python3 kaggle/l4x4/monitor.py $SP/jobs_smoke.json $SP/kag.sh
```

## C2. Mã giả đầu–cuối

```text
LAUNCHER
  hw = probe();  WPG = min(wpg, vCPU // (3*NG));  NW = NG*WPG;  thr = vCPU // NW - 1
  index = walk(/kaggle/input) by task.key/task.accept  (retry without slug if < 50 % resolved)
  parallel_read(weights, 16 threads); parallel_read(indexed images, 32 threads)          # page cache
  units = sort_by(-cost, concat(task.make_units))  ->  queue/todo
  spawn NW workers (CUDA_VISIBLE_DEVICES = i % NG, WPG, CV_THREADS = thr, expandable_segments)
  every 5 s: reclaim+respawn dead (≤2), kill silent > 900 s;  every 60 s: progress;  every 30 s: nvidia-smi
  merge each task (coverage, finiteness, L2) -> files + manifest (+ SHA-256)

WORKER
  models = build once;  decode pool = threads(CV_THREADS);  mode = TRUE FP32 by default
  while unit = claim_next(prefer = tasks already prepared):
      size = decode size of the PART (fixed)
      first time per model: mode = first of [bf16, tf32] equivalent to fp32 on 16 real images, else fp32
      first time per (size, models): bs = smallest bs ≥ 97 % of peak img/s that fits 0.9·VRAM/WPG (stop when saturated)
      for x_uint8 (pinned, padded) in prefetch(depth 3):
          xg = x.to(gpu, non_blocking)                       # one H2D per batch
          for each distinct input size: xin = resize+normalise(xg)       # once per size
          for model: y = L2(model(xin)) in its mode -> fp16 buffer ON GPU      # no sync
          OOM -> split batch in two, retry; next units bs/2
      one D2H copy per model -> parts/<uid>.npz -> mark_done
```

## C3. Triệu chứng → nguyên nhân → sửa

| Triệu chứng (manifest / log) | Nguyên nhân | Sửa |
|---|---|---|
| `gpu_util_mean` < 70 %, `img_per_s_median` thấp | CPU giải mã không kịp | Tăng `CV_THREADS` bằng cách giảm WPG; xem C7 (nvJPEG, cache RAM) |
| Util cao nhưng img/s thấp | Model ở fp32 (cổng BF16/TF32 trượt) | Xem `checks.precision`; NetVLAD fp32/tf32 là bình thường |
| Util tụt về 1 GPU cuối phiên | Đuôi: quá ít unit hoặc unit to | Công thức T3; gộp thêm task |
| `oom_splits` > 0 | Bộ nhớ thật lớn hơn lúc dò | `EXTRACT_HEADROOM=0.2`; giảm `EXTRACT_BS_CAP` |
| `batch_probe.rule = nothing_fits` | WPG quá lớn so với bộ model | WPG = 1 |
| `batch_probe.stop = cap` | Còn tăng tốc ở bs lớn nhất | Tăng `EXTRACT_BS_CAP` (mặc định 1024) |
| `tier_mismatch` | Không được cấp 4 GPU | Code tự thích nghi; kiểm grant |
| `low_resolve`, `slug_fallback` | Không tìm thấy ảnh | Sửa `slug`, `path_filter`, `key_depth` trong cfg |
| Khởi động lâu hơn 10 phút | Gắn dataset quá lớn | Bớt `--ds`; tách phiên |
| QUEUED lâu | Hàng đợi Kaggle | `monitor.py` tự đẩy lại hoặc đổi tài khoản |
| `worker_died` lặp lại | Lỗi code, hết RAM | Đọc `logs/wXX.log`; giảm WPG |

## C4. Danh mục lỗi không tối ưu (KHÔNG được mắc)

| # | Lỗi | Mất gì | Quy tắc đúng (tầng) |
|---|---|---|---|
| 1 | Chạy HMM / CPU job trên L4 x4 | 4 GPU-giờ/giờ | T0 |
| 2 | Dùng L4 x4 cho việc một tiến trình | 3 GPU ngồi không | T0 |
| 3 | Xin L4 thiếu competition grant | Bị hạ xuống T4 | T1 |
| 4 | Gắn dataset không cần | +17 phút khởi động | T1/T4 |
| 5 | Payload trong script > 1 MB | HTTP 400 | T1 |
| 6 | Smoke trên T4 thay vì L4 | Kẹt hàng đợi > 25 phút | A2.9 |
| 7 | `DataParallel` / DDP cho suy luận | Nghẽn GIL, phí đồng bộ | T2 |
| 8 | Chia cứng 4 phần | GPU chờ nhau, lỗi mất cả phần | T3 |
| 9 | Quá ít unit hoặc unit quá to | Đuôi dài | T3 |
| 10 | Unit quá nhỏ (< 30 s) | Overhead claim/lưu | T3 |
| 11 | WPG = 1 cho việc có RANSAC/PnP | GPU chờ CPU | T3/T7 |
| 12 | Mỗi worker tự đọc trọng số từ ổ mạng | ~490 s mỗi worker | T4 |
| 13 | Không đọc trước ảnh | GPU chờ ổ mạng | T4 |
| 14 | Giải mã ảnh riêng cho từng model | Nhân chi phí giải mã | T5.1 |
| 15 | Kích thước giải mã tính theo từng unit | Kết quả phụ thuộc cách chia | T5.2 |
| 16 | Tạo DataLoader đa tiến trình mỗi unit | Khởi động lặp lại | T5.3 |
| 17 | Chép float32 lên GPU / chép lại cho từng model | PCIe ×4, × số model | T5.6 |
| 18 | Resize lặp cho các model cùng input | Phí tính toán | T5.7 |
| 19 | Batch cuối lẻ kích thước | cudnn autotune lại | T5.5 |
| 20 | Dùng chung một input size cho mọi model | **Sai kết quả** (A33, A28) | T5 bảng input |
| 21 | Tin "FP32" trên L4 là FP32 thật | Số khác T4 mà không biết | T6.1 |
| 22 | Bật BF16/FP16 không kiểm | Có thể sai descriptor | T6.1 |
| 23 | Chọn batch lớn nhất vừa VRAM | Không nhanh hơn, OOM, đuôi dài | T6.2 |
| 24 | Đổi độ phân giải mà giữ batch | OOM (R16) | T6.2 |
| 25 | Dò batch không chia VRAM cho WPG | OOM khi 2 worker cùng GPU | T6.2 |
| 26 | `.cpu()` sau mỗi model mỗi batch | GPU phải đồng bộ | T6.3 |
| 27 | Để OOM làm chết cả unit | Mất việc, phải chạy lại | T6.4 |
| 28 | Không try/except quanh OpenCV RANSAC | Chết cả chunk (A29) | T7 |
| 29 | Hàng nghìn file nhỏ trong output | Tải chậm, 429 | T8 |
| 30 | Không kiểm meta / R@1 sau khi tải | Dump lệch hàng mà không biết | T9 |
| 31 | Nhiều monitor / poll quá dày | Bị chặn API, sự kiện lặp | T1/T9 |
| 32 | Chờ bằng `pgrep -f` khớp chính nó | Chờ vô hạn (R17) | — |

## C5. Checklist

**Trước khi đẩy:**

1. [ ] Đã qua T0. Ước lượng wall và GPU-giờ nằm trong hạn mức.
2. [ ] Tài khoản thuộc danh sách 5 tài khoản GPU; metadata có `NvidiaL4` + grant.
3. [ ] `python3 tests/test_hmm_core.py`, `python3 kaggle/l4x4/test_runner_local.py`, `python3 kaggle/l4x4/test_extract_local.py` đều PASS.
4. [ ] Chỉ gắn dataset cần thiết; script < 1 MB.
5. [ ] Số unit ≥ 10 × NW; WPG theo bảng T3.
6. [ ] Input từng model đúng bảng T5.
7. [ ] Đã chạy smoke trên L4 và đọc manifest (C3).

**Sau khi chạy:**

1. [ ] `checks`: `missing = dup = 0`, `oom_splits = 0` (hoặc đã hiểu lý do), `max_norm_dev ≤ 0.01`.
2. [ ] `precision` hợp lý; util ≥ 70 %.
3. [ ] Meta khớp feature bank; R@1 ảnh đơn khớp số cũ hoặc số công bố.
4. [ ] Registry, STATE, FINDINGS đã cập nhật; bảng đo ghi vào mục 11 của hướng dẫn cũ.

## C6. Số đã đo và chưa đo

| Đại lượng | Giá trị | Mức |
|---|---|---|
| Tăng tốc L4 x4 so với một T4 (k11 / k09) | 14.4× / 10.3× | [V] |
| GPU util (k11 / k09) | 72–75 % / 81–84 % | [V] |
| Đọc trước 5.6 GB ảnh | 20 s | [V] |
| Khởi động khi gắn dataset 200 GB | khoảng 17 phút | [V] |
| img/s từng model trên L4, bs chọn, chế độ precision | **chưa đo** (đường ống trích xuất chưa chạy GPU) | [H] |
| WPG 1 so với 2 cho trích xuất | **chưa đo** | [H] |
| Lợi ích của luồng giải mã bền so với DataLoader đa tiến trình | **chưa đo** (đo gián tiếp qua util và img/s ở smoke) | [H] |

## C7. Tối ưu đã cân nhắc nhưng KHÔNG bật mặc định (và vì sao)

| Tối ưu | Lý do không bật | Khi nào xem xét |
|---|---|---|
| Giải mã JPEG trên GPU (nvJPEG, `torchvision.io.decode_jpeg(device="cuda")`) | Kết quả giải mã có thể lệch nhẹ so với PIL; cần cổng kiểm cos | Khi util < 70 % do CPU giải mã, dataset JPEG |
| Cache ảnh đã giải mã trong RAM hoặc memmap | Chỉ có lợi khi chạy nhiều lượt trên cùng ảnh | Nhiều phiên trên cùng dataset |
| JPEG `draft()` (giải mã ở độ phân giải thấp trong miền DCT) | **Đổi pixel** so với giải mã đầy đủ rồi resize, ảnh hưởng độ chính xác | Không dùng |
| FP16 thay BF16 | FP16 dễ tràn số ở LayerNorm/attention; L4 có BF16 | Không dùng |
| `torch.compile` | Biên dịch 1–3 phút mỗi model × mỗi worker; shape đổi thì biên dịch lại | Phiên dài hơn 30 phút mỗi worker, sau khi kiểm cos |
| `channels_last` cho CNN | Thay đổi thứ tự cộng, cần cổng kiểm như precision | Khi NetVLAD/CosPlace là nút thắt |
| TensorRT / INT8 | Chi phí build lớn, rủi ro độ chính xác cao | Không dùng cho nghiên cứu |
| Chạy nhiều model song song bằng CUDA streams | Phức tạp, lợi nhỏ khi mỗi model đã lấp đầy GPU | Không dùng |
| Batch lớn hơn điểm bão hoà | Không nhanh hơn | Không dùng |

## C8. Bản đồ code và test

| File | Vai trò |
|---|---|
| `kaggle/l4x4/build.py` | Sinh `run.py` + `kernel-metadata.json` (l4/t4, `--smoke`, `--wpg`, `--ds`, `--payload-dataset`, task `k11:`/`k09:`/`extract:`) |
| `kaggle/l4x4/build_extract.py` | Sinh cfg trích xuất từ meta của feature bank (msls-cph/sf, rc, cmu, nord, 4s1–3, newds) |
| `kaggle/l4x4/launcher.py` | S0–S6 |
| `kaggle/l4x4/worker.py` | Vòng lặp worker |
| `kaggle/l4x4/common.py` | Hàng đợi file, heartbeat |
| `kaggle/l4x4/task_extract.py` | Trích descriptor (T5–T6) |
| `kaggle/l4x4/task_k11.py`, `task_k09.py` | 6DoF, hình học (T7) |
| `kaggle/l4x4/monitor.py` | Monitor từ ngoài (T9) |
| `kaggle/l4x4/test_runner_local.py` | Test hàng đợi, respawn, merge (worker giả chết) |
| `kaggle/l4x4/test_extract_local.py` | Test trích xuất trên CPU, gồm: thứ tự hàng, batch đệm, part nhiều cỡ với 2 cách chia unit, 3 worker = 1 worker, dò batch, chọn batch, chia đôi khi OOM |
| `research/reports/l4x4_strategy/build_doc.py` | Sinh lại tài liệu này (code mẫu trích từ code thật) |
