# REQ (Research 03) — Đợt 1 / Đợt 2

Đợt 1: 9 nhóm thực nghiệm R01–R09; 20 nodes gồm cả novelty và local gates. Ngân sách 72–160 GPU-hours.
Đợt 2: 14 nhóm R10–R23; 33 nodes gồm job theo family, gate và job có điều kiện. Ngân sách 220–480 GPU-hours.

- DOT_1_JOBS.csv: toàn bộ nodes đợt 1.
- DOT_2_JOBS.csv: toàn bộ nodes đợt 2, giữ đầy đủ dependencies (cả nội bộ đợt 2).
- GATE_DOT_1_TO_DOT_2.csv: từng cạnh trực tiếp từ đợt 1 sang đợt 2; một dòng không có nghĩa là đủ điều kiện nếu còn prerequisites khác.
- job_graph.csv là DAG chuẩn duy nhất; các bảng tách đợt chỉ là view, không thay scheduler.
- plan.md mục 8–10: giao thức thực nghiệm, tiêu chí, ngân sách, gate.

## Quy tắc mở khóa
Không chờ hết đợt 1. Khi tất cả prerequisites của một job được thỏa mãn theo ORCHESTRATION.md, Agent lập tức chuẩn bị/khởi chạy job đó. R18/R19 là rescue có điều kiện dựa trên FAIL phù hợp, không phải PASS thông thường; các job tùy chọn cần trigger riêng. Gate local Q/O độc lập. Final test chỉ mở sau RFREEZE.

| Gate | Job đợt 2 |
|---|---|
| R02 theo family | R12B |
| R03 + R04 | R14, R17 |
| R05 + R06 | R15 |
| R05 + R06 + R03N | R13 |
| RG_Q | R10 |
| RG_O | R11; R11M0 nếu đủ novelty và điều kiện |
| RG + R12B | R12 |
| R05 FAIL có capacity | R18 (rescue) |
| R07 FAIL do load, có transfer | R19 (rescue) |

Các job scale/OOD/hardware/final còn phụ thuộc nodes đợt 2, xem DAG đầy đủ.
