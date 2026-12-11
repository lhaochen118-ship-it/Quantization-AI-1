# Cách làm hay — Quy trình: bàn giao, tài liệu, giao tiếp, git, vận hành phiên Claude

> Định dạng và cách thêm mục: [`README.md`](README.md). Thêm mục mới vào cuối nhóm phù hợp, ID duy nhất.
> Tổng: 32 mục.
> Bản GỘP 11/12/2026 từ các nhánh repo cũ (claude/adoring-knuth-kq9at3, 17, claude/focused-sagan-wln53f (= claude/robust-fisher-seqnorm-allocation), gpu-tier-quant): hợp mọi mục `### <ID>`; mục khác nhau giữa nhánh giữ bản dài nhất, dòng thêm của nhánh khác ghi ở "Bổ sung (nhánh X)". Tên tài khoản thật đã ẩn danh.

## Dự án Quantization-AI (qlab V10–V14, hướng B/C; quy tắc HMM đã áp dụng vào qlab: HMMREF) (7 mục)

### HMMREF-L8 — Kiểm thời gian thực bằng `date -u`
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/ENGINEERING_LESSONS.md` Bài học kỹ thuật 8 · 27/11/2026
- **Cách làm:** Tiến độ nhanh hơn ước lượng; luôn kiểm `date -u` thay vì ước đoán thời gian.
- **Quy tắc:** Ghi mốc thời gian từ `date -u`, không suy đoán.

### HMMREF-Q9 — Việc cuối mỗi phiên
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 9
- **Cách làm:** Cuối mỗi phiên cập nhật STATE, FINDINGS, DECISIONS, ISSUES; chạy `tests/test_hmm_core.py`; commit và push.
- **Quy tắc:** Không kết thúc phiên khi tài liệu trạng thái chưa cập nhật và test lõi chưa chạy.

### HMMREF-Q10 — Quy ước nhánh git
- **Nguồn:** `sources/hmm_develop/hmm_ref/docs/07_HA_TANG_VA_QUY_TAC.md` §4 quy tắc 10
- **Cách làm:** Nhánh chính của dự án HMM là `hmm-core-localization` (đổi tên 29/11); `claude/nice-fermi-l7bzd6` là nhánh làm việc phiên cũ, giữ làm bản sao. Phiên mới fetch nhánh chính để lấy toàn bộ lịch sử, push lên nhánh người dùng hoặc hệ thống chỉ định.
- **Quy tắc:** Ghi rõ nhánh chính và nhánh push trong tài liệu hạ tầng.

### QL-A32 — Viết lại lịch sử nhánh làm việc để xoá tên tài khoản (có đồng ý)
- **Nguồn:** `experiments/qlab_docs/LESSONS_LEARNED.md` A32 · 08/12/2026
- **Cách làm:** Người dùng đồng ý. `git filter-repo` với blob- và message-callback dùng cùng ánh xạ accNN; làm trên bản clone riêng, kiểm cây cuối giống hệt và 0 tên còn lại, rồi `--force-with-lease`. main và các nhánh khác vốn sạch.
- **Quy tắc:** Viết lại lịch sử chỉ khi người dùng đồng ý, làm trên clone riêng, kiểm cây cuối trước khi `--force-with-lease`.
- Xem thêm: QL-A31

### VQ-10 — Hỏi trước khi sửa code repo/mở PR; ghi nhật ký quyết định trong handoff
- **Nguồn:** `handoff/HANDOFF_WORK.md` §2, §8, §9 · 10/12/2026
- **Cách làm:** Quy tắc chung: hỏi chủ dự án trước khi sửa code repo hoặc mở PR (ngoại lệ chỉ khi được yêu cầu trực tiếp). Handoff ghi các quyết định theo thời gian (UTC), bảng phân bổ tài khoản (chỉ tên), job đang chạy với ETA, lệnh tái thu kết quả, việc tiếp theo theo ưu tiên, câu hỏi mở và prompt mở đầu cho khung chat mới.
- **Quy tắc:** Mỗi lần đổi khung chat, viết handoff có đủ các phần trên để khung mới tiếp quản ngay mà không cần ngữ cảnh cũ.

### NEW-20261210-2 — Gộp nhánh an toàn: thử trên bản tách rời rồi so từng file
- **Nguồn:** gộp 3 nhánh vào main, 10/12/2026 (PR #1)
- **Cách làm:** `git checkout --detach origin/main` rồi `git merge` thử để thấy xung đột trước khi làm thật. Nhánh không có lịch sử chung thì dùng `--allow-unrelated-histories`. Sau khi gộp, so blob của **mọi file** ở mọi nhánh nguồn với HEAD (`git ls-tree -r` + `git rev-parse HEAD:<path>`). Chỉ những file đã chủ ý xử lý xung đột được phép khác.
- **Quy tắc:** Chỉ xoá nhánh khi bước so file cho thấy 0 file thiếu.

### NEW-20261210-3 — Một cửa vào cho AI: CLAUDE.md + README chỉ mục ở từng thư mục
- **Nguồn:** sắp xếp repo, 10/12/2026
- **Cách làm:** `CLAUDE.md` (tự nạp mỗi phiên) chỉ chứa quy tắc bắt buộc và bảng tra cứu. Kinh nghiệm và findings mỗi mục một ID, mỗi sự thật ở một chỗ, tra bằng `grep` theo ID thay vì đọc file dài.
- **Quy tắc:** Thêm tài liệu mới thì đăng ký vào README chỉ mục của thư mục, không tạo bản sao nội dung.

## Kế thừa từ HMM-Develop — vận hành (12 mục)

### HMM-CORE-9 — (HMM) Release đóng băng
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 9
- **Cách làm:** test → gate → freeze; mỗi dòng kết quả mang code SHA, phần cứng và precision.
- **Quy tắc:** Chỉ chạy đợt từ bản phát hành đã đóng băng qua gate test.
- Xem thêm: HMM-OPS-86, HMM-GAP-9

### HMM-CORE-12 — (HMM) Tài liệu sống và handoff hợp nhất
- **Nguồn:** `sources/hmm_develop/experience/README.md` 12 quy tắc cốt lõi, mục 12
- **Cách làm:** Hồ sơ STATE (3 việc tiếp theo + blocker), DECISIONS, ISSUES (giữ run invalid/superseded), HYPOTHESES (tiêu chí bác bỏ), claim–evidence matrix; một handoff hợp nhất cho phiên mới.
- **Quy tắc:** Cập nhật hồ sơ sống mỗi phiên. qlab (README 2026-12-08): hypotheses/negative_results/claim_sheet còn GAP.

### HMM-GAP-16 — (HMM→qlab) Tài liệu vận hành và các assert rẻ
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` PHẦN 3 mục 16 (L94, L95, L98, L9, L2)
- **Cách làm:** `OPERATING_GUIDE` + `STATE` + prompt bàn giao; assert script < 900 KB; test grant theo tầng.
- **Quy tắc:** Trạng thái: 01 ghi GAP; README 2026-12-08 không nêu.

### HMM-OPS-83 — (HMM) Code trong tài liệu trích tự động từ code thật
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L83; `research/reports/l4x4_strategy/build_doc.py`; `automation/md2pdf_chrome.py`
- **Cách làm:** Docs sinh bằng script trích code thật; md2pdf cần dòng trống trước danh sách.
- **Quy tắc:** qlab: tuỳ chọn.

### HMM-OPS-86 — (HMM) Một đợt = một worktree hoặc bản phát hành ở commit đã khoá
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L86; PDF2 §4 bước 3
- **Cách làm:** Mỗi đợt chạy từ commit đã khoá.
- **Quy tắc:** qlab: ĐÃ CÓ (B1: `release/` đóng băng + `RELEASE_OK`).

### HMM-OPS-94 — (HMM) Một điểm vào duy nhất cho việc đọc và chạy
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L94; `READ_ME_FIRST.md`; `handoff/HANDOFF_V10.md`; `handoff/Process/{OPERATING_GUIDE.md, MANIFEST.md, build_manifest.py}`; D41
- **Cách làm:** `READ_ME_FIRST`, bàn giao hợp nhất thành MỘT file; `MANIFEST` có sha256; `OPERATING_GUIDE` có bảng sự cố → hành động.
- **Quy tắc:** qlab: MỘT PHẦN — thêm `experiments/OPERATING_GUIDE.md`: biến môi trường, lệnh chuẩn (release, orchestrate, resume, watcher), bảng STUCK/NO_GPU/RATELIMIT/OOM/DISK/restart → hành động.

### HMM-OPS-95 — (HMM) Cuối mỗi phiên cập nhật STATE/FINDINGS/DECISIONS/ISSUES rồi commit, push
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L95; `AGENTS.md` §5
- **Cách làm:** Kết thúc phiên luôn cập nhật hồ sơ sống và push.
- **Quy tắc:** qlab: MỘT PHẦN (LESSONS_LEARNED đóng vai ISSUES) — thêm `experiments/STATE.md` ngắn: đợt đang chạy, lệnh resume, việc dở.

### HMM-OPS-96 — (HMM) Mẫu ghi một sự cố
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L96; `research/ISSUES.md` (A29–A99)
- **Cách làm:** Mã, ngày giờ UTC, triệu chứng, nguyên nhân (mình hay nền tảng), hậu quả định lượng, cách sửa (commit), quy tắc phòng ngừa, trạng thái OPEN/FIXED.
- **Quy tắc:** qlab: ĐÃ CÓ (bảng A/B trong LESSONS_LEARNED); thêm cột trạng thái và commit sửa.

### HMM-OPS-97 — (HMM) Mỗi bài học đi kèm một cơ chế tự động
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L97; `research/reports/ENGINEERING_LESSONS.md` (R1–R21)
- **Cách làm:** Biện pháp là test, assert hoặc kiểm trong orchestrator, không chỉ là chữ.
- **Quy tắc:** qlab: MỘT PHẦN (B4, B6, B11 mới là quy tắc chữ); các GAP ở PHẦN 3 biến chúng thành code.

### HMM-OPS-98 — (HMM) Có mẫu prompt bàn giao cho phiên mới
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L98; `research/handoff_v4/00_HUONG_DAN_DOC.md`; `handoff/ENVIRONMENT_UPDATE_2026-11-29.md`
- **Cách làm:** Prompt ghi thứ tự đọc; token người dùng cấp riêng.
- **Quy tắc:** qlab: GAP rẻ — thêm mục "Prompt khởi động phiên mới" vào `OPERATING_GUIDE`.

### HMM-OPS-99 — (HMM) Có mục tự đánh giá "những gì nên làm khác đi"
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L99; PDF2 §6
- **Cách làm:** Tài liệu vận hành có mục hồi cứu tự phê bình.
- **Quy tắc:** qlab: tuỳ chọn — thêm mục C2 vào LESSONS_LEARNED.

### HMM-OPS-102 — (HMM) Không âm thầm chọn đường chậm hơn để khỏi phải hỏi (D37)
- **Nguồn:** `sources/hmm_develop/experience/01_KINH_NGHIEM_VAN_HANH.md` L102; `AGENTS.md` §4 (D37/A75)
- **Cách làm:** Nếu một thao tác nhanh trong quyền được cấp (public dataset, thêm tài khoản) giúp đợt nhanh hơn thì làm, hoặc hỏi ngay.
- **Quy tắc:** Quy tắc chung cho qlab. Xem thêm: HMM-OPS-18.

## Kế thừa từ HMM-Develop — phương pháp (13 mục)

### HMM-M-1G-10 — MANIFEST SHA-256 cho tài liệu chuẩn (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.G L49 (`MANIFEST.md`, `handoff/Process/build_manifest.py`)
- **Cách làm:** HMM sinh MANIFEST SHA-256 cho tài liệu chuẩn. Quant: MỘT PHẦN (release đã có sha256 cho artifact).
- **Quy tắc:** Thêm sha256 cho docs khoá (protocol, claim matrix).

### HMM-M-1H-1 — Cập nhật STATE cuối mỗi phiên: 3 việc tiếp theo + blocker (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L50 (`research/STATE.md`, STATE_HISTORY)
- **Cách làm:** HMM cập nhật STATE mỗi phiên, lịch sử tách riêng. Quant: MỘT PHẦN — `state/STATUS.md` cũ (2026-12-05), `state/budget.md` ghi 0 GPU-giờ (sai).
- **Quy tắc:** Cập nhật STATUS/budget mỗi phiên; chuyển lịch sử sang `state/STATUS_HISTORY.md`. Xem thêm: HMM-MGAP-7.

### HMM-M-1H-2 — DECISIONS có bằng chứng và phương án bị bác (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L51
- **Cách làm:** HMM D01–D50, gồm quyết định người dùng (D28 chọn phương án nhanh hơn, D36 >2 ô → Kaggle, D37 đừng ngại hỏi, D38 tốc độ). Quant: MỘT PHẦN (`state/decision_log.md` mới D-001..D-003).
- **Quy tắc:** Ghi lại các quyết định ngầm của V10 (gptqnoact, kcal, q4b-rtx fp16, sdc follow-up) kèm lý do và "thêm sau khi thấy kết quả: có/không".

### HMM-M-1H-3 — ISSUES ledger liên kết run bị vô hiệu (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L52
- **Cách làm:** HMM ISSUES A01–A99 có trạng thái FIXED/OPEN/MITIGATED/DOCUMENTED/N/A + bằng chứng. Quant: MỘT PHẦN (`LESSONS_LEARNED.md` A1–A21 thiếu cột "run bị ảnh hưởng / trạng thái").
- **Quy tắc:** Thêm `state/issues.md` theo template §2.3, mỗi issue nêu run bị ảnh hưởng và status invalid/superseded.

### HMM-M-1H-4 — FINDINGS có mức bằng chứng (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L53
- **Cách làm:** HMM F01–F81 gắn [V]/[S]/[P]/[R]/[H]/[L]. Quant: THIẾU.
- **Quy tắc:** Tạo `state/findings.md`, vd "F-01 [S] tier W3g128 Qwen3-1.7B ΔNLL −0.040 [CI] vs best GPTQ (dev cells, 1 seed)".

### HMM-M-1H-5 — HYPOTHESES có tiêu chí ủng hộ/bác bỏ và run ID (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L54 (`research/HYPOTHESES.md`)
- **Cách làm:** HMM bảng (ID, phát biểu, support, refute, status [H]/[S+]/[S−]/[V+]/[~], run IDs). Quant: THIẾU (`state/hypotheses/` rỗng; có `templates/hypothesis_card.md`).
- **Quy tắc:** Điền ít nhất H-tier, H-proxy, H-KV-SD, H-kcal.

### HMM-M-1H-6 — Handoff hợp nhất một file, thay bản cũ, lưu trữ bản cũ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L55 (`handoff/HANDOFF_V10.md`)
- **Cách làm:** HMM handoff 5 phần (Part 0 mới, 1 khoa học, 2 vận hành, 3 resume, 4 đánh giá A* + hướng cần duyệt), bản cũ vào archive_2026-12-0x. Quant: THIẾU (nhiều file rời: RUN_PLAN_V10, RESULTS_V10, KV_SD_MECHANISM, LESSONS, integration plan).
- **Quy tắc:** Tạo `HANDOFF_Vn.md` theo template §2.7, chuyển bản cũ vào archive.

### HMM-M-1H-7 — Danh sách "Không làm nữa" và câu hỏi mở tự phê bình (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L56
- **Cách làm:** HMM HANDOFF_V10 Part 4; handoff_v4/06 bảng O1–O14 (mức độ, việc, chi phí). Quant: THIẾU.
- **Quy tắc:** Liệt kê hướng đã kill (vd biến thể tier không vượt GPTQ sau C4) để phiên sau không lặp lại.

### HMM-M-1H-8 — Plan wave có cấu trúc cố định (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L57 (`ke_hoach/KE_HOACH_V10.md`..`V12.md`)
- **Cách làm:** Đánh giá A* → danh mục ý tưởng (gate, chi phí, ★ chạy ngay) → bảng triển khai → quy tắc quyết định. Quant: MỘT PHẦN.
- **Quy tắc:** Viết RUN_PLAN_V11 theo đúng khung template §2.8.

### HMM-M-1H-9 — Review code độc lập trước wave đầy đủ (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L58 (D19)
- **Cách làm:** HMM tạm dừng để review code độc lập trước wave lớn. Quant: THIẾU (quy tắc).
- **Quy tắc:** Trước mỗi wave >10 GPU-giờ: một subagent review diff `qlab/jobs.py` + chạy smoke 1 ô.

### HMM-M-1H-10 — Đợt đầu nhỏ để đo chi phí, hiệu chỉnh mô hình chi phí (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L59 (handoff_v4/06 O13; A57/A98; RESOURCE_LEDGER)
- **Cách làm:** HMM chạy đợt nhỏ đo chi phí, có cost model và ledger tài nguyên. Quant: THIẾU (budget cũ).
- **Quy tắc:** Ghi GPU-giờ thực theo job (đọc từ log) vào `state/budget.md`, so với ước lượng của `make_plan.py`.

### HMM-M-1H-11 — Quyết định hướng/kill do người dùng duyệt; agent chỉ đề xuất (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L60
- **Cách làm:** HMM HANDOFF Part 4 "proposals need user approval". Quant: CÓ (docs/06 quy định user xác nhận Kill).
- **Quy tắc:** Cuối mỗi handoff có mục "Quyết định cần người dùng".

### HMM-M-1H-13 — Prompt mẫu cho phiên mới + thứ tự đọc + kiểm tra đầu tiên (HMM)
- **Nguồn:** `sources/hmm_develop/experience/02_KINH_NGHIEM_PHUONG_PHAP.md` §1.H L62 (`handoff_v4/00_HUONG_DAN_DOC.md` §1, §4, §5)
- **Cách làm:** HMM có thứ tự đọc kèm thời lượng, prompt mẫu, kiểm tra đầu tiên (test + tái lập 1 ô với số kỳ vọng). Quant: MỘT PHẦN (docs/06).
- **Quy tắc:** Tạo `READ_ME_FIRST.md`: thứ tự đọc, prompt mẫu, "kiểm tra đầu tiên: chạy canary bf16 PPL = X".
