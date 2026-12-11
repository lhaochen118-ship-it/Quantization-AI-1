# READ ME FIRST — HMM-Core Localization (bàn giao v8, 04/12/2026)

Định vị thị giác cho robot từ chuỗi ảnh một camera; **HMM là lõi suy luận**.
- Repo `lhaochen118-ship-it/HMM-Develop`, nhánh duy nhất `hmm-core-localization`.

**Khung chat / phiên mới: đọc theo thứ tự này.**
1. `AGENTS.md`: quy tắc bằng chứng, quy tắc của người dùng (D28, D36–D38), bảo mật.
2. **`handoff/HANDOFF_V10.md`**: một file thay cho PDF1–4 (bản PDF: `handoff/HANDOFF_V8.pdf (cũ)`). Báo cáo đợt V9: `ke_hoach/BAO_CAO_V9.md`.
   - Phần 1: mọi finding tích cực / âm, chẩn đoán, danh mục thí nghiệm, suy luận I1–I10.
   - Phần 2: vận hành.
   - Phần 3: trạng thái, resume.
   - Phần 4: đánh giá A\* và danh mục V9.
3. `research/STATE.md`: trạng thái, 3 việc tiếp theo, blocker.
4. Chỉ đọc khi cần, đây là nguồn chuẩn:
   - `research/FINDINGS.md` (F01–F67), `PROTOCOL.md` (v1–v8), `DECISIONS.md` (D01–D43), `ISSUES.md` (A01–A91);
   - `research/reports/`.

**Tóm tắt.**
- Phương pháp cuối **H35v4**: stacking 10 họ HMM chọn trên calibration, chặn M0, V1, T2.
- Dev: hơn ảnh đơn **+0,143** R@1.
- **7 tập xác nhận khoá trước, chưa từng thấy**: đều đạt, gồm G1 (Boreas 2024–25) và G3 (đêm, tuyến mới).
- **G4 (NCLT, ngoài Boreas, PROTOCOL v8):** H53 đạt (+0,0143 so với CaseVPR cùng descriptor); C7 chưa kết luận (thiếu ô MegaLoc).
- **V9:** không thành phần mới nào qua cổng; cấu trúc thắng học cùng dữ liệu 18/19 (F60); thắng JIST/SeqVLAD/sVPR (F66).
- **Cùng descriptor, thắng CaseVPR end-to-end**: +0,020 (17 dataset đã thấy), +0,0029 (G1), +0,0196 (G3; đêm +0,034).
- Âm: 3 luận đề V8, hình học có cổng P10.
- Venue: đủ RA-L / ICRA / IROS; **chưa A\***. Đường lên A\* ở Phần 4.

Bàn giao cũ, giữ nguyên:
- v7: `handoff/archive_2026-12-03/`;
- v6: `handoff/archive_2026-12-02/` (gồm `READ_ME_FIRST_v6.md`);
- v5: `handoff/archive_2026-12-01/`;
- 29/11: `handoff/archive_2026-11-29/`.
