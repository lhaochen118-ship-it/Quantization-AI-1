# Chiến lược chia việc: 4×L4, 5 phiên CPU mỗi tài khoản, nhiều tài khoản

*Dự án HMM-Core Localization. Nhánh `hmm-core-localization`. Phiên bản 2, ngày 29/11/2026 (đã áp dụng quyết định D16 của người dùng).*

*Tài liệu đi cùng: "Chiến lược tối ưu GPU L4 x4" (`CHIEN_LUOC_TOI_UU_GPU_L4x4.md`) cho **bên trong** một phiên L4 x4. Tài liệu này lo phần **giữa các phiên và giữa các tài khoản**:*

- *việc nào chạy ở đâu;*
- *gói việc vào phiên;*
- *chia phiên cho tài khoản;*
- *điều phối trực tuyến;*
- *thu kết quả.*

*Mọi đoạn code có ghi "trích tự động từ code thật" được sinh từ repo bởi `research/reports/l4x4_strategy/build_doc.py`.*

*Mức bằng chứng: [V] đo thật; [S] cài đặt + test (mô phỏng hoặc CPU cục bộ); [R] ghi chép từ nhánh khác; [L] tài liệu; [H] ước lượng.*

---

# PHẦN A — ĐỌC TRƯỚC

## A1. Mục tiêu và ràng buộc cứng

- **Mục tiêu:** giảm **thời gian từ lúc bắt đầu đến khi có kết quả cuối** (makespan) của mỗi đợt việc xuống tối thiểu.
- **Ràng buộc 1:** **không thay đổi bất kỳ con số kết quả nào.** Mọi tối ưu chỉ thay đổi *nơi* và *cách* chạy, không thay đổi *phép tính*. Phần song song hoá bên trong một job đã được chứng minh cho kết quả giống hệt từng bit (C3).
- **Ràng buộc 2:** chính sách tài khoản của người dùng (D13 + D16, 29/11):
  - **GPU:** chỉ acc21, acc30, acc11, acc25, acc22 (theo thứ tự ưu tiên).
  - **CPU:** được dùng phiên CPU của **mọi tài khoản đã được cấp token** (hiện 19; người dùng có 30 và sẽ cấp thêm khi cần), mỗi tài khoản tối đa 5 phiên cùng lúc.
  - **Thứ tự ưu tiên:** acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → các tài khoản còn lại.
  - **Không dàn trải:** chỉ dùng **ít tài khoản và ít phiên nhất** đạt makespan trong vòng 5 % so với tốt nhất. Người dùng không muốn "ỷ lại có nhiều tài khoản mà chạy spam". Cần nhiều hơn số tài khoản đã cấp thì **hỏi người dùng**.
- **Ràng buộc 3:** token không bao giờ vào repo hay log. Mọi lệnh Kaggle đi qua `kag.sh`.

## A2. Tài nguyên

| Tài nguyên | Số lượng | Mỗi đơn vị | Ghi chú |
|---|---|---|---|
| Phiên GPU L4 x4 | 5 tài khoản GPU | 4 × L4 (~22 GB), 48 vCPU, 189 GB RAM [V] | Hạn mức 30 GPU-giờ/tuần/tài khoản [R]; một giờ L4 x4 tính 4 GPU-giờ, tức khoảng 7.5 giờ wall/tuần/tài khoản |
| Phiên CPU Kaggle | mọi tài khoản đã cấp (19 hiện tại) × 5 = **tối đa 95 phiên cùng lúc**, dùng tiền tố ít nhất của danh sách ưu tiên | 4 vCPU, ~30 GB RAM [V: R15] | Không tốn hạn mức GPU. Giới hạn thời gian một phiên khoảng 12 giờ [L, cần kiểm]. Không có internet (không pip) |
| Container điều phối (phiên Claude) | 1 | 4 vCPU, có thể bị khởi động lại bất cứ lúc nào (A30, R4) | Chỉ điều phối + job rất ngắn có sẵn dữ liệu |
| API Kaggle | giới hạn theo IP [R] | — | Một bộ điều phối duy nhất; poll thưa, thích nghi |

## A3. Mười ba nguyên tắc bất biến

| # | Nguyên tắc | Bằng chứng / lý do |
|---|---|---|
| 1 | **Makespan bị chặn dưới bởi job dài nhất.** Rút ngắn job dài (song song bên trong job) có lợi hơn mọi cách sắp xếp khác | Job dài nhất: Boreas E18 khoảng 112 phút, E18c Boreas 167 phút, trong khi đa số job dưới 10 phút [V, registry] |
| 2 | **Song song bằng tiến trình, không bằng luồng BLAS** | Cùng một job: 4 luồng BLAS 199.5 s so với 1 luồng 203.4 s (không lợi); 4 tiến trình 64.7 s (nhanh hơn 3.1×) [V] |
| 3 | **Không để vCPU nào rảnh:** làn × tiến trình-mỗi-job = 4 trong mỗi phiên CPU | Cách chia cũ: 2 job/phiên trên 4 vCPU, tức một nửa số lõi bỏ không |
| 4 | **Phân bổ theo LPT** (dài trước) ở cả ba cấp: job trong phiên, phiên trong hàng đợi, phiên trên tài khoản | Giảm đuôi; mô phỏng 126 phút → 66–68 phút (C5) |
| 5 | **Dữ liệu quyết định ai chạy được:** tài khoản CPU chỉ mount được **dataset public**, không mount được output kernel riêng tư của tài khoản khác | Đã gặp với JIST/SALAD (C2) |
| 6 | **Gói job theo nguồn dữ liệu:** job cùng nguồn vào cùng phiên, để mỗi phiên mount ít nhất | Mount 200 GB làm chậm 17 phút [V] |
| 7 | **Không bao giờ vượt 5 phiên CPU mỗi tài khoản;** đẩy phiên mới đúng lúc có slot trống | Bộ điều phối trực tuyến (C8) |
| 8 | **Bộ nhớ là ràng buộc cứng:** job nặng chạy một mình trong phiên; ước lượng RAM từ số đo | Hai job Boreas trong 30 GB bị OOM kill (R15) [V] |
| 9 | **Chi phí khởi động phiên khoảng 3 phút:** job rất ngắn có sẵn dữ liệu thì chạy tại chỗ; job ngắn trên Kaggle được gom lại | [H], sẽ được đo bằng `mount_s` / `t_start_epoch` trong manifest |
| 10 | **Đường ống chồng lấp:** CPU bắt đầu ngay khi dữ liệu của nó sẵn sàng, không chờ toàn bộ GPU xong | C7 |
| 11 | **Một đợt = một commit code:** mọi phiên của đợt build từ cùng commit; commit + mã băm code ghi vào từng run | Trước 29/11: 195 run Kaggle mang `git_commit = nogit` (A36) |
| 12 | **Mọi thứ phải chạy lại được sau khi container khởi động lại:** trạng thái trên đĩa, ghi nguyên tử, merge idempotent | A30, R4, R14 |
| 13 | **Tiết kiệm tài khoản:** dùng tiền tố ngắn nhất của danh sách ưu tiên và ít phiên nhất đạt makespan ≤ 1.05 × tốt nhất; lấp tài khoản ưu tiên trước | D16. Đợt E18 + E37 chỉ cần 4 tài khoản (C5) |

## A4. Bản đồ tầng

```
C0  Phân loại việc          -> GPU-đa-tiến-trình (L4x4) | GPU-một-tiến-trình (T4) | CPU dài | CPU ngắn | rất ngắn (tại chỗ)
C1  Mô hình chi phí         -> phút & GB mỗi job, học từ registry + số đo của chính runner
C2  Dữ liệu & quyền truy cập -> mỗi job cần nguồn nào, tài khoản nào mount được (public dataset vs kernel riêng tư)
C3  Song song TRONG job      -> dò lưới calibration song song, chính xác từng bit (HMMLOC_PAR)
C4  Gói job vào phiên        -> solo (job dài, nhiều tiến trình) | làn (job ngắn, LPT trên 4 làn), theo nguồn và RAM
C5  Chia phiên cho tài khoản -> LPT trên 14×5 slot, có độ trễ push tuần tự, ghim theo dữ liệu
C6  GPU đa tài khoản         -> số phiên L4x4 song song, gom theo dataset, cân hạn mức
C7  Đường ống GPU -> CPU     -> dump của dataset nào xong trước thì CPU của dataset đó chạy trước
C8  Điều phối trực tuyến     -> lấp slot ngay khi trống, poll thích nghi, thử lại trên tài khoản khác, chạy lại được
C9  Thu kết quả & chính xác  -> merge idempotent, commit ghim lúc build, đối chiếu với run cũ
C10 Vận hành & khôi phục     -> khởi động lại container, lỗi Kaggle, hạn mức
```

---

# PHẦN B — CÁC TẦNG

## C0. Phân loại việc: đặt đúng chỗ ngay từ đầu

| Loại | Ví dụ | Đặt ở đâu | Không được |
|---|---|---|---|
| GPU chia được ≥ 4 phần, ≥ ~40 phút T4 | trích descriptor nhiều dataset, k09, k11 | **L4 x4** (tài liệu L4 x4) | Chạy trên T4 tuần tự |
| GPU một tiến trình tuần tự | k12 SeqVLAD | **T4** của tài khoản GPU | Chiếm L4 x4 (3 GPU rảnh) |
| CPU dài (≥ 20 phút) | E18 Boreas/NCLT/MSLS-cph | **Phiên CPU solo**, song song trong job | Chạy cục bộ (container chết là mất việc, R4) |
| CPU ngắn (2–20 phút) | đa số ô E18/E37 | **Phiên CPU nhiều làn** (4 job cùng lúc) | Mỗi job một phiên (phí khởi động) |
| Rất ngắn (≤ 2 phút) và dữ liệu có sẵn tại chỗ | QUT, Brisbane | **Container điều phối**, song song 4 tiến trình | Đẩy lên Kaggle (khởi động ~3 phút > việc) |
| Thống kê, bảng, merge | Holm, bảng, PDF | Container điều phối | — |

## C1. Mô hình chi phí (học từ số đo, không đoán)

Nguồn số liệu, theo thứ tự ưu tiên:

1. `research/sched/observed.jsonl`: số đo của chính runner CPU mới (wall, RAM đỉnh mỗi job, thời gian mount).
2. `compute.minutes` của mọi run trong registry.
3. Giá trị prior bảo thủ.

Thời gian khi chạy song song trong job: `t(ipar) = t1 × ((1 − f) + f / ipar)`, với `f` là tỉ lệ thời gian dò lưới.

- E18: f = 0.9, đo được 29/11.
- E37, E18c: ước lượng [H].

Phân bố chi phí thật (registry, trung vị phút mỗi job, chạy một tiến trình) [V]:

| Job | Trung vị | Max |
|---|---|---|
| E18c Boreas | 166.6 | 166.6 |
| E18 Boreas | 112.4 | 121.9 |
| E18 NCLT | 72.1 | 82.1 |
| E37 Boreas | 46.3 | 52.7 |
| E18 MSLS-cph | 41.5 | 48.4 |
| E37 NCLT | 29.5 | 37.2 |
| E18 MSLS-sf / Nordland time-warp / Nordland | 9–12 | 13–19 |
| E18 RobotCar / 4Seasons / CMU | 3–5 | 6–9 |
| E18 QUT / Brisbane, E37 phần lớn | < 2 | — |

Toàn dự án đã tiêu khoảng 82 giờ-job CPU. Một đợt chạy lại toàn bộ E18 + E37 hiện hành gồm 227 job, khoảng 39.5 giờ-lõi.

```python
# research/sched/costs.py :: CostModel  (trích tự động từ code thật)
class CostModel:
    def __init__(self, reg=REG, obs=OBS):
        self.t = collections.defaultdict(list); self.m = collections.defaultdict(list)
        if os.path.exists(reg):
            for l in open(reg):
                r = json.loads(l)
                if r.get("status") != "ok" or not isinstance(r.get("compute"), dict) or "minutes" not in r["compute"]: continue
                tag = r["run_id"].split("_")[1]; base = re.sub(r"-q\d+$", "", r["dataset"].split(":")[0])
                self.t[(tag, base)].append(float(r["compute"]["minutes"]))
        if os.path.exists(obs):
            for l in open(obs):
                o = json.loads(l); tag, base, _ = parse(o["cmd"])
                if o.get("rc") == 0:                                   # serial-equivalent minutes
                    f = GRID_FRACTION.get(tag, 0.0); ip = o.get("ipar", 1)
                    self.t[(tag, base)].append(o["wall_min"] / ((1 - f) + f / ip))
                if o.get("peak_rss_gb"):
                    self.m[base].append(o["peak_rss_gb"] / (1 + EXTRA_PER_WORKER * (o.get("ipar", 1) - 1)))

    def minutes(self, cmd, ipar=1):
        tag, base, _ = parse(cmd)
        v = self.t.get((tag, base))
        if v: t1 = statistics.median(v)
        else:
            same = [x for (tg, _), xs in self.t.items() if tg == tag for x in xs]
            t1 = statistics.median(same) if same else 10.0
        f = GRID_FRACTION.get(tag, 0.0)
        return t1 * ((1 - f) + f / max(1, ipar))

    def mem_gb(self, cmd, ipar=1):
        _, base, _ = parse(cmd)
        m1 = max(self.m[base]) if self.m.get(base) else MEM_PRIOR_GB.get(base, MEM_DEFAULT_GB)
        if "seqvlad" in cmd and base.startswith("msls"): m1 = max(m1, 16.0)   # R15
        return m1 * (1 + EXTRA_PER_WORKER * (max(1, ipar) - 1))
```

## C2. Dữ liệu và quyền truy cập: ai chạy được job nào

- **Sự thật về Kaggle** [V]: kernel của tài khoản B **không mount được** output kernel riêng tư của tài khoản A. B chỉ mount được **dataset public**, hoặc dữ liệu của chính B.
- Vì vậy mọi feature bank cần cho job CPU phải nằm trong dataset public:
  - `vpr-descriptor-dumps`;
  - `hmm-featbank-extra`;
  - `hmm-featbank-v4` (native, k13, k14; upload 29/11);
  - `hmm-seqvlad-frames`;
  - `boreas/nclt/stlucia/oxford-*-vpr-dump`.
- **Đã gỡ ghim (29/11, D16):** `hmm-featbank-v4` **version 2** (341 file, đã kiểm đủ) thêm SALAD (nb15a/b, nb16a/b) và JIST (k07, k08). Từ đây **không job nào bị ghim** vào acc21 (227/227 job E18 + E37 chạy được ở mọi tài khoản).
    - Kiểm chứng [V]: E37 Nordland/SALAD và E37 RobotCar/JIST chạy qua runner mới, **chỉ** dùng `hmm-featbank-v4` v2 và song song 2 tiến trình. Cả hai cho kết quả **giống hệt** run cũ 20261128-415 và 20261128-456.
    - Trước khi gỡ, việc bị ghim (22 job) làm makespan tăng từ 65.5 lên 82.2 phút, vì tài khoản chủ cũng là tài khoản ưu tiên số 1. Planner và bộ điều phối giờ giữ slot của tài khoản chủ cho việc bị ghim nếu còn.
- **Runner hợp nhất nguồn theo từng file:** nhiều dataset có thể cùng cung cấp một thư mục feature bank (ví dụ `vpr-descriptor-dumps` có NetVLAD 322 px, còn `hmm-featbank-v4` có `netvlad_nat` cho `dive-vpr-nb15c-dump`). Runner tạo `fb/<tên>/dump/<x>/<file>` là symlink tới nguồn đầu tiên có file đó, nên không nguồn nào che nguồn nào. Trước 29/11, runner chỉ symlink cả thư mục của nguồn đầu tiên; đã sửa và test.
- **Dữ liệu từ việc GPU mới** (D16, người dùng đồng ý kernel GPU public):
    - **Cách 1 (mặc định):** build kernel GPU với `--public`; phiên CPU dùng trực tiếp `owner/slug` làm nguồn, và thêm `"after": ["owner/slug"]` để bộ điều phối chỉ đẩy khi kernel đó COMPLETE. Không cần tải về rồi upload.
    - **Cách 2:** tải output một lần, upload thành version mới của dataset public (khi cần gộp lâu dài vào feature bank).
- Bảng nguồn dữ liệu là **một chỗ duy nhất** (`research/sched/sources.py`). Planner và dispatcher cũ đều dùng bảng này.

```python
# research/sched/sources.py :: sources_for  (trích tự động từ code thật)
def sources_for(ds, desc):
    """-> (source string or None if the job is local-only, pinned account or None)."""
    base = ds.split(":")[0].replace("-tw", "").split("-q")[0]
    if desc == "jist":
        return V4, None
    if desc.startswith("seqvlad"):
        return "ds:acc21/hmm-seqvlad-frames=hmm-k12-seqvlad," + VDD, None
    if desc.endswith("_nat") or base in ("brisbane", "qut-gp", "qut-sb", "kitti"):
        extra = [VDD] if base in ("nord", "rc", "cmu", "msls-cph", "msls-sf") else ([EXTRA] if base in ("4s", "4s2", "4s3") else [])
        return ",".join([V4] + extra), None                       # native dumps (+ meta) and k13/k14 live in hmm-featbank-v4
    if base in ("nord", "msls-cph", "msls-sf") and desc == "salad":
        return V4 + "," + VDD, None
    if base in ("nord", "rc", "cmu", "msls-cph", "msls-sf"):
        return VDD, None
    if base.startswith("nordseg") or base in ("4s", "4s2", "4s3"):
        return EXTRA, None
    if base in ("oxford", "nclt", "stlucia", "boreas"):
        slug = {"oxford": "oxford-robotcar-vpr-dump"}.get(base, f"{base}-vpr-dump")
        return f"ds:acc21/{slug}={slug}", None
    return None, None
```

## C3. Song song bên trong một job (chính xác từng bit)

- **Cơ chế:** dò lưới calibration của E18/E37/E18c gồm hàng chục đến hàng trăm lần chạy HMM **độc lập**, như kernel × β, LV × β × stay, LV+ME × γ, leak.
    - `pmap` tính các giá trị song song bằng pool **fork**: tiến trình con thừa hưởng dữ liệu đã nạp theo copy-on-write, không phải nạp lại.
    - `argmin_first` chọn **theo đúng thứ tự lưới cũ, cùng phép so sánh chặt**, nên lựa chọn y hệt vòng lặp tuần tự.
- **Bằng chứng** (29/11, chạy trong bản sao riêng, không ghi vào registry thật) [V]:

| Ô | Tuần tự | HMMLOC_PAR=4 | Kết quả |
|---|---|---|---|
| E18 4Seasons old_town NetVLAD | 203.4 s | **64.7 s (3.1×)** | `metrics.json` **giống hệt** (mọi tham số được chọn, CI, NLL) |
| E18 QUT-SB NetVLAD | 7.5 s | 3.1 s | giống hệt |
| E37 QUT-SB NetVLAD | 2.0 s | 1.7 s | giống hệt; trùng cả run cũ 20261128-381 trong registry |
| E18 4s3, OMP 1 so với 4 (tuần tự) | 203.4 s | 199.5 s | giống hệt; luồng BLAS **không** tăng tốc |

- **Cách bật:** biến môi trường `HMMLOC_PAR=k`. Runner CPU tự đặt `OMP_NUM_THREADS = vCPU // (làn × k)`.
- **RAM:** mỗi tiến trình con cấp posterior riêng. Ước lượng `m(k) = m1 × (1 + 0.5 (k − 1))` [H] cho tới khi `observed.jsonl` có số đo thật. Planner chọn k lớn nhất mà RAM còn vừa.

```python
# hmmloc/exp/par.py :: pmap  (trích tự động từ code thật)
def pmap(fn, items):
    global _FN, _ITEMS
    items = list(items); n = min(workers(), len(items))
    if n <= 1:
        return [fn(x) for x in items]
    import multiprocessing as mp
    _FN, _ITEMS = fn, items
    try:
        with mp.get_context("fork").Pool(n) as pool:
            return pool.map(_call, range(len(items)), chunksize=1)
    finally:
        _FN = _ITEMS = None
```

```python
# hmmloc/exp/par.py :: argmin_first  (trích tự động từ code thật)
def argmin_first(grid, values):
    """(value, *grid_point) of the FIRST strict minimum in grid order — the exact rule of the serial loops."""
    best = None
    for g, v in zip(grid, values):
        if best is None or v < best[0]:
            best = (v,) + tuple(g)
    return best
```

```python
# hmmloc/exp/e07_motionev.py :: sel  (trích tự động từ code thật)
def sel(grid, fn):
    grid = list(grid)                                          # values in parallel (HMMLOC_PAR), choice in grid order
    return argmin_first(grid, pmap(lambda g: B.nll("calib", fn("calib", *g)), grid))
```

## C4. Gói job vào phiên CPU

- **Job dài** (t1 ≥ 20 phút): **phiên solo**, 1 làn, `ipar` = số tiến trình lớn nhất mà RAM còn vừa (4, 2 hoặc 1).
    - Lý do: job dài quyết định makespan, nên rút ngắn nó là quan trọng nhất (nguyên tắc 1).
    - Planner thử cả phương án "không solo" và chọn phương án có makespan mô phỏng nhỏ hơn.
- **Job còn lại:**
    - nhóm theo (nguồn dữ liệu, số làn theo RAM, tài khoản bị ghim);
    - mỗi nhóm xếp LPT vào phiên 4 làn sao cho thời gian của phiên ≤ mục tiêu T;
    - T được chọn bằng cách thử {5, 10, 15, 20, 30, 45, 60, 90, 120, …} phút và giữ T cho makespan mô phỏng nhỏ nhất (hoà thì chọn ít phiên hơn).
- **Ràng buộc phiên:**
    - làn × ipar ≤ 4 vCPU;
    - tổng RAM các job chạy cùng lúc ≤ 30 − 4 GB;
    - thời gian phiên ≤ 11 giờ.
- **Bên trong phiên:** runner chạy job theo LPT trên các làn (`ThreadPoolExecutor(lanes)`), đo wall và RAM đỉnh từng job, ghi `cpu_manifest.json`.

```python
# research/sched/plan.py :: pack  (trích tự động từ code thật)
def pack(jobs, cm, target, solo=True, S=SESSION):
    """jobs -> sessions. Long jobs (>= LONG_MIN) get a solo session with exact intra-job parallelism (ipar) when `solo`;
    the rest are grouped by (data sources, lanes) and packed longest-first into sessions whose lane-makespan <= target."""
    sessions = []; buckets = collections.defaultdict(list)
    for j in jobs:
        if solo and j["t1"] >= LONG_MIN:
            ip = best_ipar(j, cm, S)
            sessions.append({"sources": j["sources"], "pin": j.get("pin"), "lanes": 1,
                             "jobs": [dict(cmd=j["cmd"], ipar=ip, est_min=round(cm.minutes(j["cmd"], ip), 2))]})
        else:
            buckets[(j["sources"], lanes_for(j, S), j.get("pin"))].append(j)
    for (src, ln, pin), js in buckets.items():
        js = sorted(js, key=lambda x: -x["t1"]); cur = []
        for j in js:
            if cur and lpt_lanes([x["t1"] for x in cur] + [j["t1"]], ln) > max(target, j["t1"]):
                sessions.append({"sources": src, "pin": pin, "lanes": ln, "jobs": [dict(cmd=x["cmd"], ipar=1, est_min=round(x["t1"], 2)) for x in cur]}); cur = []
            cur.append(j)
        if cur:
            sessions.append({"sources": src, "pin": pin, "lanes": ln, "jobs": [dict(cmd=x["cmd"], ipar=1, est_min=round(x["t1"], 2)) for x in cur]})
    for s in sessions:
        s["est_min"] = round(S["overhead_min"] + lpt_lanes([j["est_min"] for j in s["jobs"]], s["lanes"]), 2)
    return sorted(sessions, key=lambda s: -s["est_min"])
```

## C5. Chia phiên cho tài khoản

- **Mô phỏng sự kiện của bộ điều phối:**
    - phiên được đẩy **tuần tự** (khoảng 8 s mỗi lần push [H]), dài trước;
    - mỗi phiên vào tài khoản có slot trống sớm nhất; hoà thì giữ tài khoản chủ của việc bị ghim còn chờ, rồi theo **thứ tự ưu tiên** của người dùng;
    - phiên có dữ liệu bị ghim chỉ vào tài khoản chủ.
- **Chọn số tài khoản (tiết kiệm):**
    - với k = 1…N tài khoản đầu của danh sách ưu tiên và mọi cách gói, tính makespan;
    - lấy mức tốt nhất làm sàn;
    - chọn **k nhỏ nhất, rồi ít phiên nhất** có makespan ≤ 1.05 × sàn.
- **Kết quả trên khối việc thật** (227 job E18 + E37 hiện hành, chi phí từ registry) [S, mô phỏng]:

| Cách chia | Tài khoản | Số phiên | Makespan dự đoán |
|---|---|---|---|
| Cũ (`dispatch_e18_wave.py`: 2 job/phiên, 2 làn trên 4 vCPU, không song song trong job, thứ tự registry, round-robin, đẩy tất cả một lúc) | 14 (cả 19 cũng chỉ 118.8 phút) | 122 | **126.4 phút** |
| **Mới, v2** (C3 + C4 + C5, đã gỡ ghim, tiết kiệm tài khoản) | **4** (acc21, acc30, acc26, acc14) | **39** | **65.5 phút** |
| Mới, v2 + job ≤ 2 phút chạy tại chỗ (87 job, 80.7 phút-lõi) | 4 | 38 | 68.7 phút (trong biên 5 %, ít phiên hơn) |

Makespan theo số tài khoản trước khi gỡ ghim: 1 → 227 phút, 2 → 117, 3 → 94, 4 → 91, 5+ → 82 phút. Sau khi gỡ ghim, 4 tài khoản đã đạt sàn 65.5 phút. Thêm tài khoản **không** làm nhanh hơn, vì sàn là job dài nhất.

- Phần còn lại của makespan là các phiên Boreas (ipar 2 do ước lượng RAM 16 GB).
- Khi `observed.jsonl` đo được RAM thật, nếu đủ chỗ cho ipar 4 thì mỗi phiên Boreas còn khoảng 112 × (0.1 + 0.9/4) ≈ 37 phút [H].

```python
# research/sched/plan.py :: simulate  (trích tự động từ code thật)
def simulate(sessions, accounts, slots=5, S=SESSION, all_at_once=False):
    """Event simulation of the orchestrator: pushes are sequential (push_s each); a session starts when pushed into a
    free slot of the account with the most free slots; returns (makespan_min, assignment). all_at_once=True models the
    old dispatcher (everything pushed at t=0 round-robin; each account runs <= `slots` FIFO)."""
    if all_at_once:
        per = collections.defaultdict(list)
        for i, s in enumerate(sessions): per[accounts[i % len(accounts)]].append(s)
        mk = 0.0
        for a, ss in per.items():
            h = [0.0] * slots
            for s in ss: t = heapq.heappop(h) + s["est_min"]; heapq.heappush(h, t); mk = max(mk, t)
        return mk, None
    pins = {s.get("pin") for s in sessions if s.get("pin")}
    free = {a: [0.0] * slots for a in list(accounts) + [p for p in pins if p not in accounts]}; tpush = 0.0; mk = 0.0; asg = []
    for s in sessions:
        cand = [s["pin"]] if s.get("pin") else accounts            # data only mountable by its owner -> that account
        owners = {q.get("pin") for q in sessions[sessions.index(s) + 1:] if q.get("pin")}   # still-pending pinned work
        a = min(cand, key=lambda x: (min(free[x]), x in owners and not s.get("pin"), cand.index(x)))
        # earliest free slot; ties -> leave owners of pending pinned work free, then user priority
        t_slot = min(free[a]); tpush = max(tpush + S["push_s"] / 60.0, t_slot)
        free[a].remove(t_slot); end = tpush + s["est_min"]; free[a].append(end); mk = max(mk, end); asg.append((a, tpush, end))
    return mk, asg
```

## C6. GPU đa tài khoản

- **Thứ tự ưu tiên GPU** (D16): acc21 → acc30 → acc11 → acc25 → acc22.
- **Mỗi tài khoản GPU một phiên L4 x4 cùng lúc**, tối đa 5 phiên song song = 20 GPU L4. Chỉ mở nhiều phiên khi đáng.
- **Gom theo dataset** (union-find trên tập dataset cần mount): mọi task dùng chung một dataset ảnh nằm trong cùng phiên, để mỗi dataset chỉ mount một lần. Rồi chia các nhóm cho S phiên theo LPT.
- **Chọn S** (1…5):
    - wall nhỏ nhất, trong các cách chia có tổng GPU-giờ ≤ 1.25 × cách rẻ nhất;
    - chi phí khởi động `4 phút + 0.08 phút/GB mount` được trả một lần mỗi phiên;
    - tốc độ khoảng 10× một T4 [V].
- **Cân hạn mức:** phiên dài nhất vào tài khoản còn nhiều hạn mức nhất; hoà thì theo thứ tự ưu tiên. Ghi nhận GPU-giờ đã dùng vào sổ (`research/sched/gpu_ledger.jsonl`, định dạng ở C10).
- **Ví dụ** (test, số giả định cho 4 task: CMU 300, Nordland 200, RobotCar 120 + 60 phút T4):

| Cách | Kết quả |
|---|---|
| Một phiên duy nhất | 112 phút |
| Planner chọn 3 phiên song song | CMU 57 phút, Nordland 34 phút, RobotCar (cả hai task) 29 phút |
| Wall | 112 → **57 phút**, GPU-giờ tăng không quá 25 % |

```python
# research/sched/plan.py :: plan_gpu  (trích tự động từ code thật)
def plan_gpu(tasks, accounts=GPU_ACCOUNTS, quota_left_h=None, G=GPU):
    """tasks: [{"name", "t4_min", "datasets": {"slug": GB, ...}}]. Groups tasks that share datasets (mount once), then
    chooses the number of parallel L4x4 sessions S (<= #accounts) that minimises wall among the splits whose total GPU-hours
    stay within gpu_h_tolerance x the cheapest split (start-up is paid once per session), and assigns sessions to the
    accounts with the most remaining quota."""
    parent = {}
    def f(x):
        while parent.setdefault(x, x) != x: x = parent[x]
        return x
    for t in tasks:
        ds = list(t["datasets"]) or [t["name"]]
        for d in ds[1:]: parent[f(d)] = f(ds[0])
    groups = collections.defaultdict(list)
    for t in tasks: groups[f((list(t["datasets"]) or [t["name"]])[0])].append(t)
    groups = sorted(groups.values(), key=lambda g: -sum(t["t4_min"] for t in g))
    cands = []
    for S in range(1, len(accounts) + 1):
        bins = [[] for _ in range(S)]
        for g in groups:                                           # LPT over groups (dataset affinity kept)
            min(bins, key=lambda b: sum(t["t4_min"] for t in b)).extend(g)
        out = []
        for b in bins:
            if not b: continue
            gb = sum({d: v for t in b for d, v in t["datasets"].items()}.values())
            start = G["boot_min"] + G["mount_min_per_gb"] * gb; work = sum(t["t4_min"] for t in b) / G["speed_vs_t4"]
            out.append({"tasks": [t["name"] for t in b], "mount_gb": gb, "start_min": round(start, 1), "work_min": round(work, 1),
                        "wall_min": round(start + work * 1.3, 1)})
        wall = max(o["wall_min"] for o in out); gpuh = sum(4 * o["wall_min"] / 60 for o in out)
        cands.append((wall, gpuh, out))
    cheapest = min(c[1] for c in cands)
    wall, gpuh, out = min((c for c in cands if c[1] <= G["gpu_h_tolerance"] * cheapest), key=lambda c: (c[0], c[1]))
    q = dict(quota_left_h or {a: 30.0 for a in accounts})
    for o in sorted(out, key=lambda o: -o["wall_min"]):
        a = max(q, key=q.get); o["account"] = a; o["gpu_h"] = round(4 * o["wall_min"] / 60, 2); q[a] -= o["gpu_h"]
        o["quota_ok"] = q[a] >= 0
    return {"wall_min": wall, "gpu_hours": round(gpuh, 2), "sessions": out}
```

## C7. Đường ống GPU → dataset → CPU (chồng lấp)

```
GPU phiên 1 (PUBLIC, dataset X) ── COMPLETE ──> CPU phiên của X (nguồn = owner/slug, "after": [owner/slug]) bắt đầu ngay
GPU phiên 2 (PUBLIC, dataset Y) ────── COMPLETE ──────> CPU phiên của Y bắt đầu ngay
CPU job không phụ thuộc GPU mới: bắt đầu NGAY từ t = 0
(cách 2, khi cần gộp lâu dài: tải output -> version mới của dataset public -> đổi nguồn của job)
```

- Bộ điều phối hỗ trợ `"after"`: phiên CPU chờ mọi kernel trong danh sách COMPLETE, poll tối đa 1 lần/phút. Đã test bằng kernel giả: phiên phụ thuộc không bao giờ được đẩy trước khi kernel xong.

- Sắp phiên GPU sao cho dataset có **nhiều việc CPU phía sau nhất** xong trước.
- Upload bằng hardlink (R6); kiểm số file bằng `datasets files`, phân trang (`hmm-featbank-v4`: v1 225/225, v2 341/341).
- Mỗi lần thêm dữ liệu thì tạo **version mới của cùng dataset**, không tạo dataset mới, để nguồn của job không đổi.

## C8. Điều phối trực tuyến (bộ điều phối duy nhất)

`research/sched/orchestrate.py` thực hiện các quy tắc sau:

1. **Lấp slot:**
    - mỗi tick, phiên **sẵn sàng** (phụ thuộc `after` đã xong) dài nhất được đẩy vào tài khoản **ưu tiên cao nhất** còn slot trống (≤ 5 đang chạy);
    - chỉ trong các tài khoản planner đã chọn (`accounts_used`);
    - theo ghim dữ liệu và danh sách tài khoản cần tránh.
    - Test: 5 lần đẩy đầu đều vào acc21.
2. **Poll thích nghi:**
    - lần poll kế tiếp = `max(60 s, min(600 s, 25 % thời gian còn lại dự kiến))`;
    - ngân sách toàn cục ≤ 30 lệnh status mỗi phút, để không bị chặn API.
3. **Xong thì thu ngay:**
    - tải output, merge (idempotent, đánh dấu `.merged`);
    - ghi số đo vào `observed.jsonl`, để mô hình chi phí tự học;
    - commit và push (tuỳ chọn `--push-branches`).
4. **Lỗi thì thử lại một lần** trên tài khoản khác; lỗi lần 2 thì đánh dấu `failed` và báo.
5. **Chạy lại được:** trạng thái ghi nguyên tử sau mỗi thay đổi.
    - Container khởi động lại thì chạy **đúng lệnh cũ**: phiên đang chạy được gắn lại, không phiên nào bị đẩy hai lần.
    - Điều này đã được test: ngắt giữa đợt rồi chạy tiếp, 42/42 phiên thu đủ, không có push trùng, 2 phiên lỗi được chạy lại trên tài khoản khác.

```python
# research/sched/orchestrate.py :: run  (trích tự động từ code thật)
def run(plan_path, state_dir, wave, backend, accounts=CPU_ACCOUNTS, max_polls_per_min=30, tick=5.0, commit=None,
        max_ticks=None):
    os.makedirs(state_dir, exist_ok=True); sp = os.path.join(state_dir, f"state_{wave}.json")
    if os.path.exists(sp):
        st = json.load(open(sp)); print(f"[orch] resume {sp}: " + json.dumps({k: sum(1 for s in st['sessions'] if s['status'] == k) for k in {s['status'] for s in st['sessions']}}), flush=True)
    else:
        plan = json.load(open(plan_path))
        st = {"wave": wave, "created": time.time(), "accounts": plan.get("accounts_used") or list(accounts),
              "sessions": [dict(s, sid=i, status="planned", attempts=0, acc=None) for i, s in enumerate(plan["sessions"])]}
        atomic_json(sp, st)
    accounts = st.get("accounts") or list(accounts)            # parsimony: only the accounts the plan chose (D16)
    polls = []; ticks = 0; deps = {}; dep_next = 0.0
    while True:
        S = st["sessions"]; now = time.time()
        if all(s["status"] in TERMINAL for s in S): break
        running = {a: sum(1 for s in S if s["acc"] == a and s["status"] in ("pushed", "running")) for a in set(accounts) | {s.get("pin") for s in S if s.get("pin")} if a}
        # 0) dependencies (C7): a session waits until every kernel in its "after" list is COMPLETE (polled <= 1/min)
        waiting = {k for s in S if s["status"] == "planned" for k in s.get("after", []) if deps.get(k) != "complete"}
        if waiting and now >= dep_next:
            for k in sorted(waiting):
                deps[k] = backend.kernel_done(k); polls.append(now)
            dep_next = now + 60.0 * backend_scale(backend)
        # 1) fill free slots: longest ready session first, highest-priority account with a free slot (pinned -> owner)
        ready = [s for s in S if s["status"] == "planned" and all(deps.get(k) == "complete" for k in s.get("after", []))]
        for s in sorted(ready, key=lambda s: -s["est_min"]):
            cand = [s["pin"]] if s.get("pin") else [a for a in accounts if a not in s.get("avoid", [])] or accounts
            cand = [a for a in cand if running.get(a, 0) < SLOTS]
            if not cand: continue
            owners = {q.get("pin") for q in ready if q.get("pin") and q is not s}
            cand = sorted(cand, key=lambda x: (x in owners and not s.get("pin"), accounts.index(x) if x in accounts else -1))
            a = cand[0]               # user priority order (D16); owners of pending pinned work are kept for that work
            slug = f"hmm-cpu-{wave}-{s['sid']:03d}" + (f"-r{s['attempts']}" if s["attempts"] else "")
            try:
                kdir = backend.build(s, a, slug); backend.push(a, slug, kdir)
            except Exception as e:
                print(f"[orch] push failed {a}/{slug}: {str(e)[:200]}", flush=True); s.setdefault("avoid", []).append(a)
                atomic_json(sp, st); continue
            s.update(status="pushed", acc=a, slug=slug, t_push=now, next_poll=now + max(60.0, 0.5 * s["est_min"] * 60) * backend_scale(backend))
            running[a] = running.get(a, 0) + 1; atomic_json(sp, st)
            print(f"[orch] push {a}/{slug} est {s['est_min']:.0f} min ({len(s['jobs'])} jobs, lanes {s['lanes']})", flush=True)
        # 2) adaptive polling with a global budget
        polls = [t for t in polls if now - t < 60]
        due = sorted([s for s in S if s["status"] in ("pushed", "running") and s["next_poll"] <= now], key=lambda s: s["next_poll"])
        for s in due:
            if len(polls) >= max_polls_per_min: break
            polls.append(now); k = backend.status(s["acc"], s["slug"])
            el = (now - s["t_push"]) / 60.0 / backend_scale(backend); rem = max(0.0, s["est_min"] - el)
            s["next_poll"] = now + max(60.0, min(600.0, 0.25 * rem * 60)) * backend_scale(backend)
            if k in ("running", "queued", "unknown"):
                s["status"] = "running" if k == "running" else s["status"]
            elif k == "complete":
                out = backend.collect(s["acc"], s["slug"]); n = merge(out, f"{s['acc']}/{s['slug']}", state_dir)
                s.update(status="collected", t_done=now, merged=n); print(f"[orch] done {s['acc']}/{s['slug']} merged {n} runs", flush=True)
                if commit: commit(s)
            elif k == "error":
                s["attempts"] += 1; s.setdefault("avoid", []).append(s["acc"])
                if s["attempts"] >= 2:
                    s["status"] = "failed"; print(f"[orch] FAILED twice {s['slug']}", flush=True)
                else:
                    s.update(status="planned"); print(f"[orch] error {s['acc']}/{s['slug']} -> retry on another account", flush=True)
            atomic_json(sp, st)
        ticks += 1
        if max_ticks and ticks >= max_ticks: return st
        time.sleep(tick)
    print(f"[orch] wave {wave} finished: {sum(1 for s in st['sessions'] if s['status'] == 'collected')} collected, "
          f"{sum(1 for s in st['sessions'] if s['status'] == 'failed')} failed", flush=True)
    return st
```

## C9. Thu kết quả và bảo toàn độ chính xác

| Bảo đảm | Cách làm | Kiểm chứng |
|---|---|---|
| Kết quả không phụ thuộc nơi chạy | Code đóng gói nguyên khối vào mỗi kernel (`build_cpu.py`); mỗi job có bản sao repo riêng | E37 QUT-SB chạy qua runner mới trùng run cũ 20261128-381 |
| Song song trong job chính xác | `pmap` + `argmin_first` | C3: giống hệt từng bit |
| Biết chính xác code nào sinh ra run | `build_commit` + `code_sha` ghi trong manifest; merge ghi vào `git_commit`/`code_sha` của run | Test merge: `0098dc4+dirty(remote)`, `code_sha fa91c9f4…` |
| Merge không trùng | Bỏ qua dòng kế thừa, khoá theo (kernel, run_id), `.merged` | Chạy merge 2 lần: lần 2 thêm 0 dòng |
| Một đợt = một commit | Build mọi phiên của đợt từ cùng commit; không sửa code `hmmloc/` khi đợt đang chạy | `code_sha` giống nhau trên mọi run của đợt |

```python
# kaggle/cpu/build_cpu.py :: code_identity  (trích tự động từ code thật)
def code_identity():
    """(commit, code_sha): git HEAD (+dirty flag) and a content hash of the shipped code (mtime-independent)."""
    h = hashlib.sha256()
    for d, subs, fs in sorted(os.walk(os.path.join(ROOT, "hmmloc"))):
        subs[:] = sorted(s for s in subs if s != "__pycache__")
        for f in sorted(fs):
            if f.endswith(".py"):
                p = os.path.join(d, f); h.update(os.path.relpath(p, ROOT).encode()); h.update(open(p, "rb").read())
    g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()
    commit = g("rev-parse", "--short", "HEAD") + ("+dirty" if g("status", "--porcelain", "hmmloc") else "")
    return commit, h.hexdigest()[:16]
```

## C10. Vận hành và khôi phục

- **Container khởi động lại:** chạy lại `orchestrate.py` với cùng `state_dir` và `--wave`. Không đẩy lại tay.
- **Kernel lỗi:**
    - đọc log (`jobs/*/research/logs/job.log` trong output);
    - `oom_suspect = true` thì giảm làn hoặc ipar của job đó (mô hình RAM sẽ học);
    - lỗi code thì sửa, rồi chạy một **đợt mới** (commit mới), không trộn vào đợt cũ.
- **Hạn mức GPU:** mỗi phiên GPU ghi một dòng vào `research/sched/gpu_ledger.jsonl`, dạng `{"account", "kernel", "start_utc", "wall_min", "gpus": 4}`. GPU-giờ của tuần = Σ wall × gpus / 60 trong 7 ngày gần nhất. Trước khi mở phiên L4 x4 phải kiểm hạn mức còn lại.
- **Khi Kaggle từ chối push** (hết slot, 400, quota): bộ điều phối đánh dấu tránh tài khoản đó cho phiên này rồi thử tài khoản khác.

---

# PHẦN C — THỰC HÀNH

## C-1. Runbook một đợt CPU (ví dụ: chạy lại E18 + E37)

```bash
export SP=<scratchpad>; export HMMLOC_FB=$SP/fb                       # FB tại chỗ (nếu có) -> job <= 2 phút chạy tại chỗ
python3 tests/test_hmm_core.py && python3 research/sched/test_sched.py     # G0 + test bộ lập lịch
git status --short hmmloc/  # phải sạch: một đợt = một commit
python3 research/sched/plan.py registry:E18,E37 $SP/plan_w7.json           # in ra makespan mới so với cách cũ
python3 research/sched/orchestrate.py $SP/plan_w7.json $SP/orch --wave w7 --kag $SP/kag.sh --scratch $SP \
        --push-branches hmm-core-localization,claude/nice-fermi-l7bzd6 > $SP/orch_w7.log 2>&1 &
# job tại chỗ (local_jobs trong plan): chạy song song 4 tiến trình, mỗi job HMMLOC_PAR=1
python3 -c "import json;print('\n'.join(json.load(open('$SP/plan_w7.json'))['local_jobs']))" > research/jobs_w7_local.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 bash research/run_queue.sh 4 research/jobs_w7_local.txt   # 4 tiến trình × 1 luồng
# theo dõi: grep -E "push|done|error|FAILED|finished" $SP/orch_w7.log
# xong: python3 research/make_*_table.py ; python3 research/handoff_v4/make_all_results.py
```

## C-2. Mã giả toàn cục

```text
jobs   = cells to run (one job = one (experiment, dataset, descriptor, seed))
cost   = CostModel(observed.jsonl ∪ registry ∪ prior)                       # minutes(ipar), mem(ipar)
place  = C0: tiny & local data -> container ; GPU -> L4x4/T4 plan (plan_gpu) ; rest -> CPU sessions
CPU:   for solo in {True, False}, T in TARGETS:
           sessions = pack(jobs, solo, T)        # long: own session, max ipar that fits RAM ; short: LPT on 4 lanes <= T
           makespan = simulate(sessions)         # sequential pushes, <= 5 per account, pins, LPT
       keep the best (makespan, #sessions)
GPU:   groups = union(datasets) ; for S in 1..5: LPT groups -> S sessions ; keep min wall with GPU-h <= 1.25 x min
RUN:   orchestrate: fill free slots (longest first) -> poll adaptively -> collect+merge+observe -> retry once elsewhere
       GPU outputs -> dataset version -> release dependent CPU jobs (pipeline overlap)
VERIFY: same commit for the wave ; merged rows carry build commit + code sha ; tables regenerated from registry
```

## C-3. Triệu chứng → sửa

| Triệu chứng | Nguyên nhân | Sửa |
|---|---|---|
| Makespan thật ≫ dự đoán, do một phiên kéo dài | Job dài chưa song song trong job, hoặc ước lượng sai | Kiểm `ipar` trong plan; module mới phải dùng `pmap` trong vòng dò lưới |
| `oom_suspect` | RAM ước lượng thấp | Đợt sau tự học từ `observed.jsonl`; tạm thời giảm ipar/làn |
| Nhiều phiên chờ ở một tài khoản | Ghim dữ liệu | Đưa dữ liệu lên dataset public (C2) |
| Push lỗi liên tục ở một tài khoản | Quota, khoá, hết slot do phiên ngoài đợt | Bộ điều phối tự tránh; kiểm trên web Kaggle |
| API trả 429 / bị chặn | Poll quá dày | Giảm `--max-polls-per-min` |
| Run mới khác run cũ dù cùng cấu hình | Code khác commit; dữ liệu khác version | So `git_commit`/`code_sha`; kiểm version dataset |
| CPU rảnh trong khi chờ GPU | Không chồng lấp | C7: chạy ngay job không phụ thuộc GPU |

## C-4. Danh mục lỗi không tối ưu (KHÔNG được mắc)

| # | Lỗi | Mất gì | Quy tắc |
|---|---|---|---|
| 1 | Mỗi phiên CPU chỉ 2 job trên 4 vCPU | 50 % lõi | A3.3, C4 |
| 2 | Chạy job dài một tiến trình | Makespan × 3 | A3.1, C3 |
| 3 | Tăng `OMP_NUM_THREADS` để "nhanh hơn" | Không lợi (đo được) | A3.2 |
| 4 | Thứ tự job theo registry / ngẫu nhiên | Đuôi dài | A3.4 |
| 5 | Round-robin tài khoản, đẩy tất cả một lúc | Hàng đợi lệch, vượt slot | C5, C8 |
| 6 | Một job rất ngắn một phiên | 3 phút khởi động cho vài giây việc | C0, C4 |
| 7 | Gắn mọi dataset vào mọi phiên | Mount chậm | A3.6 |
| 8 | Hai job nặng chung một phiên | OOM, chạy lại | A3.8 |
| 9 | Dùng output kernel riêng tư làm nguồn cho tài khoản khác | Job không chạy được (thiếu dữ liệu) | C2 |
| 10 | Chờ toàn bộ GPU xong mới chạy CPU | Mất thời gian chồng lấp | C7 |
| 11 | Poll mỗi kernel mỗi phút | Bị chặn API | C8 |
| 12 | Đẩy lại tay sau khi container khởi động lại | Phiên trùng, kết quả trùng | C8, C10 |
| 13 | Sửa `hmmloc/` khi đợt đang chạy | Một đợt hai phiên bản code | A3.11, C9 |
| 14 | Merge tay, quên `.merged` | Dòng trùng hoặc thiếu | C8, C9 |
| 15 | Mở 5 phiên L4 x4 cho việc nhỏ | GPU-giờ cho khởi động | C6 |
| 16 | Nhiều phiên GPU cùng mount một dataset khổng lồ | Mount lặp | C6 |
| 17 | Chạy job dài trong container điều phối | Mất việc khi container khởi động lại | C0, R4 |
| 18 | Chia test set của một ô ra nhiều phiên | Metric/CI sai (bootstrap cần đủ sequence) | C3: chỉ song song phần dò lưới |
| 19 | Dùng GPU cho HMM | Tốn hạn mức vô ích | C0 |
| 20 | Không kiểm số file sau upload dataset | Job thiếu dữ liệu | C7, R6 |
| 21 | Rải việc ra mọi tài khoản đang có | Lãng phí tài nguyên dùng chung, trái ý người dùng (D16) | A3.13, C5 |
| 22 | Phiên thường chiếm slot của tài khoản chủ dữ liệu bị ghim | Việc bị ghim phải chờ (82 thay vì 65 phút) | C2, C5 |
| 23 | Nhiều nguồn cùng cấp một thư mục feature bank mà chỉ symlink cả thư mục | Nguồn sau bị che, job thiếu descriptor | C2 (runner hợp nhất theo file) |

## C-5. Checklist

**Trước đợt:**

1. [ ] `tests/test_hmm_core.py`, `research/sched/test_sched.py`, `kaggle/l4x4/test_*` đều PASS.
2. [ ] `git status hmmloc/` sạch; ghi commit của đợt.
3. [ ] Mọi nguồn dữ liệu của job là dataset public (hoặc job được ghim đúng chủ).
4. [ ] `plan.py` in makespan và so với cách cũ; job dài có `ipar > 1`.
5. [ ] Bộ điều phối chạy nền với `state_dir` trên đĩa; log riêng.

**Sau đợt:**

1. [ ] `collected` = tổng phiên, `failed` = 0 (hoặc đã xử lý).
2. [ ] Mọi run mới có `git_commit` và `code_sha` của đợt.
3. [ ] So vài ô với run cũ cùng cấu hình (phải trùng).
4. [ ] Bảng sinh lại từ registry; STATE / FINDINGS / ISSUES cập nhật; push lên cả hai nhánh.

## C-6. Số đã đo và chưa đo

| Đại lượng | Giá trị | Mức |
|---|---|---|
| Tăng tốc song song trong job (E18 4s3, 4 tiến trình) | 3.1×, kết quả giống hệt | [V] |
| Luồng BLAS 4 so với 1 | không tăng tốc, kết quả giống hệt | [V] |
| Makespan đợt E18 + E37: cũ so với mới | 126.4 phút (14 tài khoản, 122 phiên) → 65.5 phút (4 tài khoản, 39 phiên) | [S, mô phỏng trên chi phí thật] |
| Job SALAD / JIST chỉ từ dataset public v2, song song 2 tiến trình | giống hệt run cũ 415 / 456 | [V] |
| Khởi động phiên CPU, độ trễ push | 3 phút, 8 s | [H]; đo từ đợt tới (`mount_s`, `t_start_epoch` so với `t_push`) |
| RAM mỗi job (trừ Boreas) | prior | [H]; đo từ đợt tới (`peak_rss_gb`) |
| Giới hạn số phiên CPU khi tài khoản có phiên GPU chạy | chưa biết | [H] |
| Hạn mức và giới hạn phiên GPU | 30 GPU-giờ/tuần [R] | kiểm trên web Kaggle |

## C-7. Quyết định của người dùng (29/11, D16) — đã áp dụng

1. **CPU:** được dùng phiên CPU của **tất cả** tài khoản đã cấp (người dùng có 30, cấp thêm khi cần), nhưng **không dàn trải**: planner chọn ít tài khoản nhất (C5). Cần nhiều hơn số đã cấp thì **hỏi người dùng**.
2. **Gỡ ghim:** đồng ý. Đã đưa JIST + SALAD vào `hmm-featbank-v4` v2. Thứ tự ưu tiên tài khoản: acc21 → acc30 → acc26 → acc14 → acc15 → acc11 → còn lại.
3. **Kernel GPU public:** đồng ý (`build.py --public`; C7 cách 1).

## C-8. Bản đồ code

| File | Vai trò |
|---|---|
| `hmmloc/exp/par.py` | `pmap`, `argmin_first`: song song chính xác trong job |
| `hmmloc/exp/e07_motionev.py`, `e21_offline.py`, `e15_vmodels.py` | Dò lưới dùng `pmap` |
| `kaggle/cpu/build_cpu.py` | Kernel CPU: làn × ipar, LPT trong phiên, đo wall + RAM, commit + code sha |
| `research/merge_remote_runs.py` | Merge idempotent; ghi commit lúc build |
| `research/sched/sources.py` | Nguồn dữ liệu và tài khoản ghim của mỗi job (một chỗ duy nhất) |
| `research/sched/accounts.py` | Chính sách tài khoản D16: danh sách ưu tiên, tài khoản đã cấp, tài khoản GPU |
| `research/sched/costs.py` | Mô hình chi phí và RAM |
| `research/sched/plan.py` | Gói phiên, mô phỏng, so với cách cũ, kế hoạch GPU đa tài khoản |
| `research/sched/orchestrate.py` | Điều phối trực tuyến, chạy lại được |
| `research/sched/test_sched.py` | Test: mô hình chi phí, ràng buộc gói, makespan tốt hơn cách cũ, GPU gom theo dataset, điều phối có lỗi + khởi động lại |
| `research/dispatch_e18_wave.py` | **Cũ**, chỉ giữ để tra cứu |
