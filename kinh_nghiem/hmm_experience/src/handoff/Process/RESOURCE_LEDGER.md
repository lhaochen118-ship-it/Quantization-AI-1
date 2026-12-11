# Sổ tài nguyên (resource ledger) — sinh tự động từ log của các kernel đã chạy

*Nguồn: log kernel Kaggle (thời gian tính từ lúc kernel bắt đầu chạy, **không** gồm hàng đợi / khởi động), log monitor, manifest của launcher L4x4 và runner CPU, bảng A của `research/reports/RUN_REPORT.md` (k01–k08). Sinh bởi `handoff/Process/build_ledger.py` ngày 29/11/2026. Kernel không còn log trong scratchpad thì không được tính.*

## Tổng theo tài khoản

| Tài khoản | GPU-giờ (đo từ log) | Phiên CPU | Phút CPU (wall trong phiên) |
|---|---|---|---|
| acc21 | 6.15 | 14 | 251 |
| acc25 | 1.44 | 0 | 0 |
| acc30 | 1.20 | 0 | 0 |
| acc11 | 0.76 | 0 | 0 |
| acc16 | 0.63 | 7 | 161 |
| acc01 | 0.42 | 9 | 147 |
| acc26 | 0.31 | 10 | 107 |
| ? | 0.26 | 1 | 8 |
| acc24 | 0.23 | 11 | 207 |
| acc14 | 0.22 | 10 | 274 |
| acc28 | 0.16 | 7 | 152 |
| acc20 | 0.00 | 7 | 351 |
| acc18 | 0.00 | 11 | 314 |
| acc15 | 0.00 | 8 | 308 |
| acc29 | 0.00 | 10 | 288 |
| acc12 | 0.00 | 8 | 184 |
| acc07 | 0.00 | 7 | 168 |
| acc23 | 0.00 | 7 | 147 |
| acc13 | 0.00 | 7 | 144 |

**Tổng:** 11.79 GPU-giờ, 134 phiên CPU, 53.6 giờ CPU-phiên. 0 kernel không có thời lượng đo được.

Ghi chú:
- Hạn mức GPU Kaggle tính theo tuần (30 GPU-giờ/tài khoản [R]); số ở đây là tổng toàn dự án (27–29/11), không phải theo tuần.
- Trước D13 (28/11 sáng), k09 v1 đã chạy trên ~10 tài khoản rồi bị thay bằng bản no-op (A29); các kernel đó không còn log nên không có trong sổ.
- Phút CPU là thời gian chạy bên trong phiên (sau khi khởi động); phiên CPU không tốn hạn mức GPU.
- **GPU trên tài khoản ngoài 5 tài khoản GPU:** chỉ xảy ra TRƯỚC D13 (28/11 sáng), khi D10 cho phép dùng các tài khoản lab cho GPU song song (k09/k11/k12 T4). Từ D13, GPU chỉ chạy trên 5 tài khoản GPU (đánh dấu `trước D13` ở bảng chi tiết).
- Tài khoản suy ra từ log monitor, hoặc từ `kernel-metadata.json` của lần push cuối khi không có log monitor.

## Chi tiết từng kernel

| Loại | Tài khoản | Kernel | Thiết bị | Phút | GPU-giờ | Nguồn số |
|---|---|---|---|---|---|---|
| CPU | ? | vmb | CPU 4 vCPU | 8.2 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-a33-nord-cosplace-nat | CPU 4 vCPU | 8.5 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-boreasq8-netvlad | CPU 4 vCPU | 104.0 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w3-ox-megaloc | CPU 4 vCPU | 3.1 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w3-stlucia-dinov2 | CPU 4 vCPU | 5.7 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w4-003 | CPU 4 vCPU | 8.1 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w4-017 | CPU 4 vCPU | 8.3 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w4-034 | CPU 4 vCPU | 5.4 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w6-003 | CPU 4 vCPU | 2.0 | – | cpu_manifest |
| CPU | acc01 | hmm-cpu-w6-019 | CPU 4 vCPU | 1.8 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-fb-boreas | CPU 4 vCPU | 11.2 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-seqvlad-cmu | CPU 4 vCPU | 5.1 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-w3-msls-sf-dinov2 | CPU 4 vCPU | 12.8 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-w4-013 | CPU 4 vCPU | 28.0 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-w4-030 | CPU 4 vCPU | 6.1 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-w4-044 | CPU 4 vCPU | 102.8 | – | cpu_manifest |
| CPU | acc07 | hmm-cpu-w6-015 | CPU 4 vCPU | 2.2 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-fb-oxford | CPU 4 vCPU | 0.6 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-seqvlad-nord | CPU 4 vCPU | 11.1 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w3-msls-cph-dinov2 | CPU 4 vCPU | 43.0 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w4-011 | CPU 4 vCPU | 0.0 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w4-028 | CPU 4 vCPU | 8.8 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w4-042 | CPU 4 vCPU | 71.7 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w6-013 | CPU 4 vCPU | 2.1 | – | cpu_manifest |
| CPU | acc12 | hmm-cpu-w6-027 | CPU 4 vCPU | 46.7 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-nclt-megaloc | CPU 4 vCPU | 70.3 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w3-cmu-mixvpr | CPU 4 vCPU | 5.2 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w4-010 | CPU 4 vCPU | 2.9 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w4-027 | CPU 4 vCPU | 8.5 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w4-041 | CPU 4 vCPU | 3.5 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w6-012 | CPU 4 vCPU | 1.2 | – | cpu_manifest |
| CPU | acc13 | hmm-cpu-w6-026 | CPU 4 vCPU | 52.8 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-a33-cmu-netvlad-nat | CPU 4 vCPU | 3.9 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-boreasq8-cosplace | CPU 4 vCPU | 113.3 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w3-ox-dinov2 | CPU 4 vCPU | 3.5 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w3-vm-rc-netvlad | CPU 4 vCPU | 10.4 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w4-004 | CPU 4 vCPU | 8.0 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w4-018 | CPU 4 vCPU | 14.4 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w4-035 | CPU 4 vCPU | 6.2 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w5-boreas-netvlad | CPU 4 vCPU | 110.6 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w6-004 | CPU 4 vCPU | 3.3 | – | cpu_manifest |
| CPU | acc14 | hmm-cpu-w6-020 | CPU 4 vCPU | 1.0 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-boreasq8-megaloc | CPU 4 vCPU | 104.4 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w3-nord-mixvpr | CPU 4 vCPU | 11.0 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w3-vm-nclt-netvlad | CPU 4 vCPU | 111.6 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w4-006 | CPU 4 vCPU | 12.0 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w4-023 | CPU 4 vCPU | 13.4 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w4-037 | CPU 4 vCPU | 9.0 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w6-006 | CPU 4 vCPU | 9.9 | – | cpu_manifest |
| CPU | acc15 | hmm-cpu-w6-022 | CPU 4 vCPU | 37.2 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-fb-nclt | CPU 4 vCPU | 7.4 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-seqvlad-rc | CPU 4 vCPU | 7.8 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-w3-msls-cph-mixvpr | CPU 4 vCPU | 41.4 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-w4-012 | CPU 4 vCPU | 14.2 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-w4-029 | CPU 4 vCPU | 6.1 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-w4-043 | CPU 4 vCPU | 82.1 | – | cpu_manifest |
| CPU | acc16 | hmm-cpu-w6-014 | CPU 4 vCPU | 2.3 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-a33-rc-cosplace-nat | CPU 4 vCPU | 7.5 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-seqvlad-4s2 | CPU 4 vCPU | 8.4 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-stlucia-salad | CPU 4 vCPU | 5.5 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w3-boreasq8-dinov2 | CPU 4 vCPU | 111.6 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w3-ox-cosplace | CPU 4 vCPU | 3.0 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w4-001 | CPU 4 vCPU | 12.9 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w4-015 | CPU 4 vCPU | 41.5 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w4-032 | CPU 4 vCPU | 5.9 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w4-046 | CPU 4 vCPU | 114.6 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w6-001 | CPU 4 vCPU | 1.6 | – | cpu_manifest |
| CPU | acc18 | hmm-cpu-w6-017 | CPU 4 vCPU | 1.6 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-nclt-netvlad | CPU 4 vCPU | 72.1 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w3-rc-dinov2 | CPU 4 vCPU | 6.9 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w3-vm-boreasq8-netvlad | CPU 4 vCPU | 166.7 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w4-007 | CPU 4 vCPU | 14.6 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w4-024 | CPU 4 vCPU | 16.6 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w4-038 | CPU 4 vCPU | 44.7 | – | cpu_manifest |
| CPU | acc20 | hmm-cpu-w6-023 | CPU 4 vCPU | 29.7 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-msls | CPU 4 vCPU | 47.3 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-seqvlad-msls-cph | CPU 4 vCPU | 48.4 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-seqvlad-msls-sf | CPU 4 vCPU | 12.4 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-vmodels-a | CPU 4 vCPU | 20.6 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4-020 | CPU 4 vCPU | 16.4 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4-021 | CPU 4 vCPU | 17.1 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4-022 | CPU 4 vCPU | 37.0 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4j-0 | CPU 4 vCPU | 14.9 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4j-1 | CPU 4 vCPU | 7.0 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4j-2 | CPU 4 vCPU | 8.4 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w4j-3 | CPU 4 vCPU | 6.3 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w6-009 | CPU 4 vCPU | 4.1 | – | cpu_manifest |
| CPU | acc21 | hmm-cpu-w6-010 | CPU 4 vCPU | 10.8 | – | cpu_manifest |
| CPU | acc21 | hmm-k06-nvmdiag [OK] | CPU | 0.8 | – | RUN_REPORT |
| CPU | acc23 | hmm-cpu-nclt-cosplace | CPU 4 vCPU | 81.4 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w3-rc-mixvpr | CPU 4 vCPU | 7.0 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w3-vm-ox-netvlad | CPU 4 vCPU | 4.1 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w4-008 | CPU 4 vCPU | 17.4 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w4-025 | CPU 4 vCPU | 5.4 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w4-039 | CPU 4 vCPU | 3.5 | – | cpu_manifest |
| CPU | acc23 | hmm-cpu-w6-024 | CPU 4 vCPU | 28.2 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-a33-rc-netvlad-nat | CPU 4 vCPU | 6.6 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-seqvlad-4s | CPU 4 vCPU | 4.5 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-stlucia-cosplace | CPU 4 vCPU | 5.1 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w3-msls-sf-mixvpr | CPU 4 vCPU | 14.4 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w3-ox-netvlad | CPU 4 vCPU | 3.0 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w4-000 | CPU 4 vCPU | 6.5 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w4-014 | CPU 4 vCPU | 41.8 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w4-031 | CPU 4 vCPU | 0.0 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w4-045 | CPU 4 vCPU | 122.0 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w6-000 | CPU 4 vCPU | 1.7 | – | cpu_manifest |
| CPU | acc24 | hmm-cpu-w6-016 | CPU 4 vCPU | 1.5 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-a33-nord-netvlad-nat | CPU 4 vCPU | 11.5 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-seqvlad-4s3 | CPU 4 vCPU | 6.2 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-stlucia-megaloc | CPU 4 vCPU | 5.7 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w3-nclt-dinov2 | CPU 4 vCPU | 48.5 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w3-ox-salad | CPU 4 vCPU | 3.2 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w4-002 | CPU 4 vCPU | 16.2 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w4-016 | CPU 4 vCPU | 7.8 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w4-033 | CPU 4 vCPU | 5.2 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w6-002 | CPU 4 vCPU | 1.9 | – | cpu_manifest |
| CPU | acc26 | hmm-cpu-w6-018 | CPU 4 vCPU | 1.1 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-nclt-salad | CPU 4 vCPU | 81.9 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w3-cmu-dinov2 | CPU 4 vCPU | 5.2 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w4-009 | CPU 4 vCPU | 3.0 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w4-026 | CPU 4 vCPU | 7.5 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w4-040 | CPU 4 vCPU | 3.7 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w6-011 | CPU 4 vCPU | 4.4 | – | cpu_manifest |
| CPU | acc28 | hmm-cpu-w6-025 | CPU 4 vCPU | 46.0 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-a33-cmu-cosplace-nat | CPU 4 vCPU | 6.4 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-boreasq8-salad | CPU 4 vCPU | 113.6 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w3-nord-dinov2 | CPU 4 vCPU | 11.2 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w3-vm-brisbane-megaloc | CPU 4 vCPU | 2.2 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w4-005 | CPU 4 vCPU | 15.7 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w4-019 | CPU 4 vCPU | 9.4 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w4-036 | CPU 4 vCPU | 4.9 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w5-boreas-salad | CPU 4 vCPU | 119.6 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w6-005 | CPU 4 vCPU | 4.3 | – | cpu_manifest |
| CPU | acc29 | hmm-cpu-w6-021 | CPU 4 vCPU | 1.1 | – | cpu_manifest |
| GPU | ? | hmm-a33-mslscph | T4 | 15.8 | 0.26 | kernel log |
| GPU | acc01 (trước D13) | hmm-k09-geo-cmu3 | T4 | 12.3 | 0.20 | kernel log |
| GPU | acc01 (trước D13) | hmm-k12-seqvlad-4s | T4 | 13.1 | 0.22 | kernel log |
| GPU | acc11 | hmm-k11-6dof-cmu0 | T4 | 13.3 | 0.22 | kernel log |
| GPU | acc11 | hmm-k12-seqvlad-cmu | T4 | 12.6 | 0.21 | kernel log |
| GPU | acc11 | hmm-k13-newds | T4 | 19.7 | 0.33 | kernel log |
| GPU | acc14 (trước D13) | hmm-k09-geo-cmu4 | T4 | 13.1 | 0.22 | kernel log |
| GPU | acc16 (trước D13) | hmm-k11-6dof-4s2 | T4 | 37.5 | 0.63 | kernel log |
| GPU | acc18 (trước D13) | hmm-k09-geo-cmu0 | T4 | 0.1 | 0.00 | kernel log |
| GPU | acc20 (trước D13) | hmm-k11-6dof-cmu1 | T4 | 0.1 | 0.00 | kernel log |
| GPU | acc21 | hmm-a33-4s1 | T4 | 15.0 | 0.25 | kernel log |
| GPU | acc21 | hmm-a33-4s2 | T4 | 18.6 | 0.31 | kernel log |
| GPU | acc21 | hmm-a33-mslscph-l4 | L4 x4 | 11.2 | 0.74 | kernel log |
| GPU | acc21 | hmm-a33-rcnord | T4 | 36.8 | 0.61 | kernel log |
| GPU | acc21 | hmm-k01-nordseg [OK] | T4 | 51.3 | 0.85 | RUN_REPORT |
| GPU | acc21 | hmm-k02-4s-stopgo [OK (lỗi ghi ] | T4 | 15.9 | 0.27 | RUN_REPORT |
| GPU | acc21 | hmm-k03-4s-scene2 [OK] | T4 | 40.7 | 0.68 | RUN_REPORT |
| GPU | acc21 | hmm-k04-4s-scene3 [OK] | T4 | 27.2 | 0.45 | RUN_REPORT |
| GPU | acc21 | hmm-k05-pnp v1 [INVALID (A27] | T4 | 27.0 | 0.45 | RUN_REPORT |
| GPU | acc21 | hmm-k05-pnp v2 [OK] | T4 | 19.5 | 0.33 | RUN_REPORT |
| GPU | acc21 | hmm-k07-jist v3 [OK] | T4 | 18.4 | 0.31 | RUN_REPORT |
| GPU | acc21 | hmm-k08-jist4s v3 [OK] | T4 | 13.4 | 0.22 | RUN_REPORT |
| GPU | acc21 | hmm-l4-k11 | L4 x4 | 10.1 | 0.68 | kernel log |
| GPU | acc24 (trước D13) | hmm-k09-geo-rc0 | T4 | 6.4 | 0.11 | kernel log |
| GPU | acc24 (trước D13) | hmm-k12-seqvlad-nord | T4 | 7.5 | 0.12 | kernel log |
| GPU | acc25 | hmm-a33-4s3 | T4 | 16.0 | 0.27 | kernel log |
| GPU | acc25 | hmm-a33-cmu | T4 | 31.9 | 0.53 | kernel log |
| GPU | acc25 | hmm-k09-geo-rc1 | T4 | 0.1 | 0.00 | kernel log |
| GPU | acc25 | hmm-k12-seqvlad-rc | T4 | 4.2 | 0.07 | kernel log |
| GPU | acc25 | hmm-l4-k09 | L4 x4 | 8.6 | 0.57 | kernel log |
| GPU | acc26 (trước D13) | hmm-k09-geo-cmu2 | T4 | 13.2 | 0.22 | kernel log |
| GPU | acc26 (trước D13) | hmm-k12-seqvlad-mslssf | T4 | 5.4 | 0.09 | kernel log |
| GPU | acc28 (trước D13) | hmm-k11-6dof-cmu3 | T4 | 9.6 | 0.16 | kernel log |
| GPU | acc30 | hmm-a33-mslssf | T4 | 14.9 | 0.25 | kernel log |
| GPU | acc30 | hmm-a33-newds | T4 | 11.5 | 0.19 | kernel log |
| GPU | acc30 | hmm-k09-geo-cmu1 | T4 | 0.1 | 0.00 | kernel log |
| GPU | acc30 | hmm-k12-seqvlad-mslscph | T4 | 17.9 | 0.30 | kernel log |
| GPU | acc30 | hmm-k14-kitti | T4 | 27.4 | 0.46 | kernel log |

## Đợt có điều phối 30/11 (W0–W4) — sinh bởi `handoff/Process/build_ledger_waves.py`

*Phút phiên = thời điểm thu − thời điểm đẩy (gồm hàng đợi và khởi động Kaggle). Nguồn: `$SP/orch/state_<wave>.json` (container 30/11) và `research/sched/gpu_ledger.jsonl`.*

| Đợt | Bắt đầu (UTC) | Wall (phút) | Phiên | Job | Tài khoản: phiên / phút phiên |
|---|---|---|---|---|---|
| W0 | 2026-11-30 09:17 | 74 | 5 | 5 | acc21: 5 / 164 |
| W1 | 2026-11-30 09:40 | 147 | 75 | 231 | acc30: 5 / 698, acc26: 10 / 588, acc24: 16 / 586, acc18: 25 / 596, acc01: 19 / 582 |
| W3 | 2026-11-30 13:18 | 153 | 125 | 161 | acc21: 7 / 648, acc30: 10 / 534, acc26: 13 / 514, acc24: 29 / 470, acc18: 29 / 465, acc01: 37 / 470 |

Tổng CPU: 205 phiên, 6314 phút phiên (105.2 giờ); theo tài khoản: acc21 12 / 812 phút, acc30 15 / 1232 phút, acc26 23 / 1101 phút, acc24 45 / 1056 phút, acc18 54 / 1061 phút, acc01 56 / 1052 phút.

| GPU | Tài khoản | Kernel | Bắt đầu (UTC) | Wall (phút) | GPU | GPU-giờ | Việc |
|---|---|---|---|---|---|---|---|
| L4x4 | acc25 | `acc25/hmm-l4-k09-4s` | 2026-11-30T09:46Z | 16.8 | 4 | 1.12 | k09 4Seasons x3 (79692 pairs), W2 |
| L4x4 | acc25 | `acc25/hmm-l4-k09-w4` | 2026-11-30T12:52Z | 33.0 | 4 | 2.20 | k09 W4a oxford/rc/4s/4s2 (partial: A61 OOM), 251k pairs measured |
| L4x4 | acc25 | `acc25/hmm-l4-k09-w4b` | 2026-11-30T13:30Z | 22.0 | 4 | 1.47 | k09 W4b 4s2/4s3/cmu remainder, 174845 pairs |

Tổng GPU 30/11: 4.78 L4-GPU-giờ.


## Đợt có điều phối 01/12 (W6–W14, bàn giao v6) — sinh bởi `handoff/Process/build_ledger_waves.py`

*Phút phiên = thời điểm thu − thời điểm đẩy (gồm hàng đợi và khởi động Kaggle). Nguồn: `$SP/orch/state_<wave>.json` (container 01–02/12) và `research/sched/gpu_ledger.jsonl`.*

| Đợt | Bắt đầu (UTC) | Wall (phút) | Phiên | Job | Tài khoản: phiên / phút phiên |
|---|---|---|---|---|---|
| W6A | 2026-12-01 13:35 | 71 | 64 | 157 | acc21: 5 / 245, acc30: 5 / 122, acc26: 5 / 140, acc14: 6 / 151, acc15: 5 / 76, acc11: 5 / 80, acc24: 5 / 69, acc25: 5 / 62, acc18: 5 / 70, acc01: 5 / 60, acc29: 5 / 62, acc22: 5 / 66, acc20: 3 / 32 |
| W6A2 | 2026-12-01 14:52 | 36 | 1 | 1 | acc21: 1 / 36 |
| W6B | 2026-12-01 14:39 | 50 | 15 | 21 | acc26: 6 / 192, acc14: 5 / 119, acc24: 4 / 110 |
| W6B2 | 2026-12-01 16:54 | 165 | 1 | 7 | acc11: 1 / 165 |
| W6C | 2026-12-01 13:30 | 5 | 2 | 4 | acc21: 2 / 9 |
| W7A | 2026-12-01 14:44 | 23 | 10 | 28 | acc18: 5 / 55, acc01: 5 / 34 |
| W7B | 2026-12-01 15:02 | 7 | 10 | 29 | acc21: 5 / 33, acc30: 5 / 33 |
| W7W | 2026-12-01 16:56 | 14 | 7 | 20 | acc24: 7 / 46 |
| W7X | 2026-12-01 15:57 | 43 | 8 | 21 | acc07: 8 / 148 |
| W7Y | 2026-12-01 16:06 | 42 | 7 | 20 | acc11: 7 / 182 |
| W7Z | 2026-12-01 16:03 | 45 | 7 | 20 | acc24: 7 / 197 |
| W8B | 2026-12-01 17:01 | 153 | 35 | 152 | acc07: 7 / 750, acc13: 7 / 768, acc12: 7 / 707, acc16: 5 / 519, acc11: 9 / 398 |
| W8B2 | 2026-12-01 18:02 | 26 | 2 | 3 | acc24: 2 / 28 |
| W8C | 2026-12-01 15:42 | 89 | 11 | 22 | acc21: 6 / 233, acc13: 5 / 41 |
| W8D | 2026-12-01 15:28 | 72 | 68 | 152 | acc30: 7 / 127, acc14: 7 / 125, acc15: 7 / 130, acc11: 5 / 63, acc24: 5 / 70, acc25: 5 / 63, acc18: 5 / 67, acc01: 5 / 74, acc29: 5 / 79, acc22: 5 / 66, acc20: 5 / 70, acc23: 5 / 59, acc28: 2 / 15 |
| W8E | 2026-12-01 16:40 | 80 | 84 | 152 | acc25: 12 / 269, acc18: 12 / 243, acc01: 12 / 230, acc29: 10 / 196, acc22: 10 / 158, acc20: 10 / 254, acc23: 10 / 173, acc28: 8 / 132 |
| W8F | 2026-12-01 18:19 | 36 | 24 | 34 | acc30: 7 / 132, acc14: 7 / 104, acc15: 10 / 115 |
| W8G | 2026-12-01 18:56 | 153 | 7 | 17 | acc30: 7 / 674 |
| W10 | 2026-12-01 16:53 | 108 | 8 | 30 | acc30: 5 / 208, acc14: 3 / 12 |
| W11 | 2026-12-01 17:14 | 82 | 6 | 17 | acc21: 6 / 286 |
| W12 | 2026-12-01 19:47 | 30 | 10 | 15 | acc21: 3 / 78, acc26: 5 / 104, acc11: 2 / 24 |
| W12B | 2026-12-01 20:24 | 90 | 13 | 20 | acc21: 6 / 259, acc26: 5 / 87, acc11: 2 / 24 |
| W13 | 2026-12-01 21:56 | 4 | 4 | 8 | acc21: 4 / 12 |
| W14 | 2026-12-01 22:13 | 111 | 8 | 60 | acc30: 5 / 402, acc14: 3 / 66 |

Tổng CPU: 412 phiên, 11287 phút phiên (188.1 giờ); theo tài khoản: acc21 38 / 1192 phút, acc30 41 / 1698 phút, acc26 21 / 522 phút, acc14 31 / 577 phút, acc15 22 / 321 phút, acc11 31 / 936 phút, acc24 30 / 519 phút, acc25 22 / 394 phút, acc18 27 / 435 phút, acc01 27 / 397 phút, acc29 20 / 337 phút, acc22 20 / 289 phút, acc20 18 / 356 phút, acc07 15 / 898 phút, acc13 12 / 809 phút, acc12 7 / 707 phút, acc16 5 / 519 phút, acc23 15 / 232 phút, acc28 10 / 146 phút.

