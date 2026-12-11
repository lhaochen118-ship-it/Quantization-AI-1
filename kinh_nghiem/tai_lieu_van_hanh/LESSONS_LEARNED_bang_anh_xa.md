> **[kinh_nghiem] Bản chép từ repo cũ** `Quantization-AI-`, `experiments/qlab_docs/LESSONS_LEARNED.md` (giống hệt ở nhánh 17, claude/adoring-knuth-kq9at3, claude/focused-sagan-wln53f, gpu-tier-quant; blob 38853d4) — chỉ là BẢNG ÁNH XẠ ID cũ → ID mới; nội dung A*/B* nằm trong ../experience_faults và ../experience_good; các dòng QL-C* trỏ tới positive/negative_findings của repo cũ (không chuyển, clean-room). Đường dẫn bên trong là của repo cũ. Chép ngày 11/12/2026.

# LESSONS LEARNED (V10–V14) — đã chuyển

Ngày 10/12/2026, toàn bộ nội dung file này (A1–A48, B1–B13, C1–C4, các rủi ro số học, checklist) đã được chuyển nguyên ý, có phân loại, sang:
- [`experience_faults/`](../../experience_faults/README.md): lỗi đã mắc
- [`experience_good/`](../../experience_good/README.md): cách làm hay, checklist trước khi đẩy job (`QL-CHK-*`)
- [`positive_findings/`](../../positive_findings/README.md), [`negative_findings/`](../../negative_findings/README.md): bài học khoa học có số liệu (`QL-C*`)

ID mới = `QL-` + ID cũ. Code ghi "LESSONS A44" thì tra `grep -rn "QL-A44" experience_*`. Dòng **Nguồn** của các mục `QL-*` trỏ về file này. Nguyên văn đầy đủ: `git show 8bd897e:experiments/LESSONS_LEARNED.md`.

| ID gốc (LESSONS_LEARNED) | ID mới | Loại | File đích |
|---|---|---|---|
| A1 | QL-A1 | faults | ../../experience_faults/experiences_code.md |
| A2 | QL-A2 | faults | ../../experience_faults/experiences_GPU.md |
| A3 | QL-A3 | faults | ../../experience_faults/experiences_code.md |
| A4 | QL-A4 | faults | ../../experience_faults/experiences_code.md |
| A5 | QL-A5 | faults | ../../experience_faults/experiences_code.md |
| A6 | QL-A6 | faults | ../../experience_faults/experiences_code.md |
| A7 | QL-A7 | faults | ../../experience_faults/experiences_code.md |
| A8 | QL-A8 | faults | ../../experience_faults/experiences_code.md |
| A9 | QL-A9 | faults | ../../experience_faults/experiences_code.md |
| A10 | QL-A10 | faults | ../../experience_faults/experiences_GPU.md |
| A11 | QL-A11 | faults | ../../experience_faults/experiences_GPU.md |
| A12 | QL-A12 | faults | ../../experience_faults/experiences_GPU.md |
| A13 | QL-A13 | faults | ../../experience_faults/experiences_code.md |
| A14 | QL-A14 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A15 | QL-A15 | faults | ../../experience_faults/experiences_threads.md |
| A16 | QL-A16 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A17 | QL-A17 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A18 | QL-A18 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A19 | QL-A19 | good | ../../experience_good/experiences_accounts.md |
| A20 | QL-A20 | faults | ../../experience_faults/experiences_threads.md |
| A21 | QL-A21 | good | ../../experience_good/experiences_kaggle_platform.md |
| A22 | QL-A22 | faults | ../../experience_faults/experiences_code.md |
| A23 | QL-A23 | faults | ../../experience_faults/experiences_research_method.md |
| A24 | QL-A24 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A25 | QL-A25 | faults | ../../experience_faults/experiences_threads.md |
| A26 | QL-A26 | faults | ../../experience_faults/experiences_code.md |
| A27 | QL-A27 | good | ../../experience_good/experiences_threads.md |
| A28 | QL-A28 | faults | ../../experience_faults/experiences_data.md |
| A29 | QL-A29 | good | ../../experience_good/experiences_code.md |
| A30 | QL-A30 | faults | ../../experience_faults/experiences_threads.md |
| A31 | QL-A31 | faults | ../../experience_faults/experiences_accounts.md |
| A32 | QL-A32 | good | ../../experience_good/experiences_process.md |
| A33 | QL-A33 | faults | ../../experience_faults/experiences_research_method.md |
| A34 | QL-A34 | faults | ../../experience_faults/experiences_research_method.md |
| A35 | QL-A35 | faults | ../../experience_faults/experiences_GPU.md |
| A36 | QL-A36 | faults | ../../experience_faults/experiences_code.md |
| A37 | QL-A37 | faults | ../../experience_faults/experiences_code.md |
| A38 | QL-A38 | good | ../../experience_good/experiences_research_method.md |
| A39 | QL-A39 | good | ../../experience_good/experiences_GPU.md |
| A40 | QL-A40 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| A41 | QL-A41 | faults | ../../experience_faults/experiences_code.md |
| A42 | QL-A42 | faults | ../../experience_faults/experiences_GPU.md |
| A43 | QL-A43 | faults | ../../experience_faults/experiences_GPU.md |
| A44 | QL-A44 | faults | ../../experience_faults/experiences_GPU.md |
| A45 | QL-A45 | faults | ../../experience_faults/experiences_CPU.md |
| A46 | QL-A46 | faults | ../../experience_faults/experiences_CPU.md |
| A47 | QL-A47 | faults | ../../experience_faults/experiences_GPU.md |
| A48 | QL-A48 | faults | ../../experience_faults/experiences_CPU.md |
| B1 | QL-B1 | faults | ../../experience_faults/experiences_code.md |
| B2 | QL-B2 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| B3 | QL-B3 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| B4 | QL-B4 | faults | ../../experience_faults/experiences_code.md |
| B5 | QL-B5 | faults | ../../experience_faults/experiences_CPU.md |
| B6 | QL-B6 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| B7 | QL-B7 | faults | ../../experience_faults/experiences_GPU.md |
| B8 | QL-B8 | faults | ../../experience_faults/experiences_data.md |
| B9 | QL-B9 | faults | ../../experience_faults/experiences_process.md |
| B10 | QL-B10 | faults | ../../experience_faults/experiences_kaggle_platform.md |
| B11 | QL-B11 | faults | ../../experience_faults/experiences_threads.md |
| B12 | QL-B12 | faults | ../../experience_faults/experiences_GPU.md |
| B13 | QL-B13 | faults | ../../experience_faults/experiences_process.md |
| C. Bài học khoa học, mục 1 | QL-C1 | faults | ../../experience_faults/experiences_research_method.md |
| C. Bài học khoa học, mục 2 | QL-C2 | good | ../../experience_good/experiences_research_method.md |
| C. Bài học khoa học, mục 3 | QL-C3 | good | ../../experience_good/experiences_research_method.md |
| C. Bài học khoa học, mục 4 | QL-C4 | faults | ../../experience_faults/experiences_research_method.md |
| CHECKLIST mục 1 | QL-CHK-1 | good | ../../experience_good/experiences_code.md |
| CHECKLIST mục 2 | QL-CHK-2 | good | ../../experience_good/experiences_code.md |
| CHECKLIST mục 3 | QL-CHK-3 | good | ../../experience_good/experiences_code.md |
| CHECKLIST mục 4 | QL-CHK-4 | good | ../../experience_good/experiences_GPU.md |
| CHECKLIST mục 5 | QL-CHK-5 | good | ../../experience_good/experiences_kaggle_platform.md |
| CHECKLIST mục 6 | QL-CHK-6 | good | ../../experience_good/experiences_threads.md |
| CHECKLIST mục 7 | QL-CHK-7 | good | ../../experience_good/experiences_threads.md |
| CHECKLIST mục 8 | QL-CHK-8 | good | ../../experience_good/experiences_accounts.md |
| CHECKLIST mục 9 | QL-CHK-9 | good | ../../experience_good/experiences_kaggle_platform.md |
| CHECKLIST mục 10 | QL-CHK-10 | good | ../../experience_good/experiences_threads.md |
| CHECKLIST mục 11 | QL-CHK-11 | good | ../../experience_good/experiences_accounts.md |
| CHECKLIST mục 12 | QL-CHK-12 | good | ../../experience_good/experiences_kaggle_platform.md |
| CHECKLIST mục 13 | QL-CHK-13 | good | ../../experience_good/experiences_threads.md |
| Rủi ro số học đã phòng trước, mục 1 | QL-NUM-1 | good | ../../experience_good/experiences_code.md |
| Rủi ro số học đã phòng trước, mục 2 | QL-NUM-2 | good | ../../experience_good/experiences_code.md |
| Rủi ro số học đã phòng trước, mục 3 | QL-NUM-3 | good | ../../experience_good/experiences_GPU.md |
| Rủi ro số học đã phòng trước, mục 4 | QL-NUM-4 | good | ../../experience_good/experiences_GPU.md |
| Rủi ro số học đã phòng trước, mục 5 | QL-NUM-5 | good | ../../experience_good/experiences_GPU.md |
