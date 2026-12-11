# G1 — new, never-evaluated confirmation data (Boreas Road Trip 2024–2025, Glen Shields)

Track G1 of `ke_hoach/KE_HOACH_V8.md`. Built 02/12/2026 03:30–04:45 UTC. **No localization, retrieval, HMM or recall was
computed on any of these sequences** (only extraction + format checks below). They stay never-evaluated for a later
pre-registered test.

## 1. What exists

| Kaggle dataset (public, CC BY 4.0) | content |
|---|---|
| `acc21/boreas-vpr-dump-v6` | `dump/<desc>/boreas_<seq>.npy` (6 descriptors) + `dump/meta/boreas_<seq>.npz`, `README.md`, `G1_manifest.json` (per-kernel manifests, SHA-256 of every file, verification numbers). 98 dump files, 4.3 GB. Status `ready` at 04:40 UTC |
| `acc21/boreas-vpr-images-v6` | 640-px JPEG q90, exactly the files the descriptors were extracted from; uploaded as one tar per sequence, which Kaggle extracted to `boreas_<seq>/<seq>/<timestamp_us>.jpg` (row order = meta `names`), 4.3 GB, status `ready`; for G2 (end-to-end image methods) |

Format = `boreas-vpr-dump` exactly: float16, L2-normalised (max |‖x‖−1| ≤ 2.4e-4), dims cosplace 2048, dinov2 1536,
megaloc 8448, mixvpr 4096, netvlad 4096, salad 8448; meta keys names (int64 µs), C (easting, northing, alt), rpy, vel,
dmi, gyro_yaw, seq. File names do not collide with the old dump, so both can live in one feature-bank folder.

| sequence | frames | path (m) | median / p95 distance of all GT poses to the 2020-11-26 map trajectory | conditions (2 frames inspected by eye) | kernel |
|---|---|---|---|---|---|
| boreas-2024-12-03-10-24 | 5741 | 7940 | 0.6 / 3.1 m (full loop) | sun, dry, leafless | acc26/hmm-g1-boreas-e |
| boreas-2024-12-03-12-54 | 5829 | 7932 | 0.4 / 1.8 m | sun / cloud, dry | acc26/hmm-g1-boreas-e |
| boreas-2024-12-05-14-25 | 5757 | 7945 | 0.7 / 3.2 m | overcast, light snow on verges | acc21/hmm-g1-boreas-a |
| boreas-2025-01-08-10-59 | 6185 | 7949 | 0.5 / 2.9 m | low winter sun, dry road | acc30/hmm-g1-boreas-c |
| boreas-2025-01-08-11-22 | 6171 | 7936 | 0.5 / 1.8 m | low winter sun, dry road | acc30/hmm-g1-boreas-d |
| boreas-2025-01-08-12-28 | 6104 | 7950 | 0.4 / 1.7 m | low winter sun, dry road | acc30/hmm-g1-boreas-d |
| boreas-2025-02-15-16-58 | 6165 | 7958 | 0.5 / 1.7 m | **snowfall**, snow-covered road, drops on lens | acc21/hmm-g1-boreas-val-t4 |
| boreas-2025-02-15-17-19 | 5783 | 7945 | 0.5 / 1.5 m | **snowfall**, snow-covered road, late afternoon | acc21/hmm-g1-boreas-a |
| boreas-2025-02-21-14-51 | 6013 | 7945 | 0.5 / 1.7 m | sun, deep snowbanks | acc30/hmm-g1-boreas-c |
| boreas-2025-02-22-11-32 | 6088 | 7941 | 0.5 / 1.7 m | sun, snowbanks | acc21/hmm-g1-boreas-b |
| boreas-2025-02-22-12-26 | 5987 | 7945 | 0.4 / 1.3 m | sun, snowbanks | acc21/hmm-g1-boreas-b |
| boreas-2025-09-22-13-16 | 5967 | 7940 | 0.5 / 1.7 m | overcast, early-autumn foliage | acc26/hmm-g1-boreas-f |
| boreas-2024-12-23-17-01 | 3919 | 5411 | **PARTIAL**: 28 % of poses < 10 m from the route | **night**, wet snow / drops on lens | acc14/hmm-g1-boreas-g |
| boreas-2024-12-23-17-18 | 3939 | 5402 | **PARTIAL**: 27 % of poses < 10 m | **night**, wet snow / drops on lens | acc26/hmm-g1-boreas-f |

12 full Glen Shields loops (71 790 frames) + 2 partial night drives (7 858 frames). The 2024–25 drives are 3–4 years after
the 2020–21 dump (a genuine long-term shift: construction, signage, vegetation). Same camera model and resolution
(2448×2048 PNG), new intrinsics calibration (focal 1457.6 vs 1436.9 px), 10 Hz instead of 20 Hz before the 1 m sub-sampling.

**Same fixed ENU frame [V]:** every full loop lies at median 0.4–0.7 m (p95 ≤ 3.2 m) from the map traversal
boreas-2020-11-26-13-58 of `boreas-vpr-dump` (`camera_poses.csv` of both, KD-tree, all pose rows).

## 2. Why these sequences (and what is blocked)

- The S3 bucket has 13 extra 2020–21 Glen Shields sequences (2020-12-04-14-00, 2021-01-26-10-59, 2021-02-09-12-55,
  2021-03-09-14-23, 2021-04-22-15-00, 2021-06-29-18-53, 2021-06-29-20-43, 2021-09-08-21-00, 2021-09-09-15-28,
  2021-10-05-15-35, 2021-10-26-12-35, 2021-11-06-18-55, 2021-11-28-09-18). **Blocked: they are the Boreas benchmark test
  split — `applanix/` holds only `dmi.csv` and `imu_raw.csv`, no `camera_poses.csv` / GPS, so there is no ground truth.**
- The Boreas Road Trip release (2022-08-05, 2024-12, 2025) adds 70 sequences. Route check of all of them against the map
  trajectory: 12 are full Glen Shields loops (all taken here); 2024-12-03-13-13/13-34, 2024-12-05-14-12, 2024-12-10-* and
  the 4 night drives 2024-12-23-16-27/16-44/17-01/17-18 overlap 19–29 %; 2025-02-15-15-58…16-33 and 2025-02-22-11-24,
  11-52, 12-01, 12-09, 12-18 are partial loops (2.7 km, 84–90 % on route, snowfall on 02-15); the rest (2022-08-05-*,
  2024-12-04-*, 2025-07-18-*, 2025-08-06-*, 2025-08-13-*) are other routes (median distance 2–77 km).
- Only the two darkest night drives were dumped (night was a requested condition); dusk 16-27/16-44 and the partial
  snowfall/sunny loops of 02-15 / 02-22 are **not** dumped (remaining option, ~9.8 k + ~9.4 k frames, ~2 T4 kernels).
- 4Seasons (secondary) was not needed and not touched.

Licence: Boreas and Boreas Road Trip are **CC BY 4.0** (utiasASRL/pyboreas `DATA_LICENSE.md`, read 02/12/2026), so the
derived datasets are public with attribution in their READMEs.

## 3. Pipeline (kaggle/g1_boreas/) and fidelity to the original dump

- `nb15_cells.py`: the extraction cells of the original dump **verbatim** (code cells of `nb15_src/10_p0.src`,
  `20_extract.src`, `25_extra.src` on branch `hmm-navigation`, concatenated exactly as `automation/make_dump_boreas.py`):
  same models/weights (`acc21/bundle`, `acc21/vpr-descriptor-weights`), 322×322 PIL resize for all six,
  fp16 autocast, batch 64, DataLoader 4 workers, L2 → float16.
- `dl_src.py`: frame selection (≥ 1 m, PNG must exist), PNG → 640-px JPEG q90, DMI/IMU interpolation and the `np.savez`
  call copied verbatim from `make_dump_boreas.py`. Selection reproduces the published names exactly (local check on
  boreas-2020-11-26-13-58: 6469/6469 names identical, C/rpy diff 0).
- `worker_tail.py`: one process per GPU, `extract_multi` verbatim, `CONFIG.USE_BF16=False` (the original ran on T4 → fp16);
  `launcher_src.py`: per-sequence download processes, file queue, respawn, checks (rows = meta rows, finite, norm, dims),
  manifest with SHA-256, one JPEG tar per sequence. `build.py` assembles `run.py` (28 KB) + metadata (`l4` / `t4`).
- **Hardware: Tesla T4 ×2 (same GPU type as the original dump), internet ON.** L4x4 was tried first and refused:
  `kernels push` → `400 Bad Request` on `SaveKernel` for `machine_shape NvidiaL4` + `competition_sources
  gemma-4-developer-agent` + `enable_internet true`; the identical kernel on T4 was accepted. The job is bound by the S3
  download (17–34 MB/s, ~1 000 s per sequence) and PNG decoding, not by the GPU (≈ 22 img/s per T4 for all six models),
  so T4 cost little; a 2-stage L4 variant (CPU download kernels → L4 extraction without internet) was not needed.

**Extractor verification [V]** (`kaggle/g1_boreas/verify_cmp.py`; every kernel re-extracted every 100th 1 m frame of the
EXISTING boreas-2021-01-26-11-22, the validation kernel also every 20th of it and every 40th of boreas-2020-11-26-13-58;
893 frame-extractions compared with `boreas-vpr-dump`, no retrieval):

| | cosplace | dinov2 | megaloc | mixvpr | netvlad | salad |
|---|---|---|---|---|---|---|
| min cosine | 0.999999 | 0.999997 | 0.999990 | 0.999999 | 0.999718 | 0.999988 |
| max abs diff | 1.5e-4 | 3.5e-4 | 2.0e-4 | 1.1e-4 | 1.7e-3 | 1.0e-3 |

Meta of the re-extracted frames (names, C, rpy, vel, dmi, gyro_yaw) identical to the published dump (max diff 0).
Descriptors are not bit-identical (0 exact rows), consistent with a newer Kaggle image (torch 2.11.0+cu130,
Pillow 13.0.0: JPEG encoder / kernels); all differences are at fp16 rounding level.

**Pose / odometry sanity [V]:** names strictly increasing, max step 2.4 m, path 7932–7958 m per full loop (old dump
7424–7966), DMI and IMU cover every frame. DMI is a raw 24-bit counter: ~1918 pulses/m (median of per-frame ratios,
1916–1923 on all 14) with one wrap of 2^24 in most sequences — **the old dump behaves the same** (1923 pulses/m,
wrap of 16.78 M); unwrap with `np.unwrap`-style modulo 2^24 before using it as odometry (the frame straddling a wrap has
an interpolated, meaningless value).

## 4. Resources

7 T4×2 kernels + 1 validation kernel, all COMPLETE first try, 0 failed downloads, 0 worker deaths, all `all_ok`:
session wall 15.0 (val) + 20.7 + 25.3 + 24.2 + 25.1 + 22.0 + 19.5 + 12.1 = **164 min ≈ 2.7 T4-session hours**
(acc21 61 min, acc30 49, acc26 42, acc14 12). L4x4: 0 h (refused). Kernel outputs (also usable
directly via `kernel_sources`): `acc21/hmm-g1-boreas-{val-t4,a,b}`, `acc30/hmm-g1-boreas-{c,d}`,
`acc26/hmm-g1-boreas-{e,f}`, `acc14/hmm-g1-boreas-g`.

## 5. Loader proposal (text only — `hmmloc/` not edited)

Install `boreas-vpr-dump-v6/dump/*` into the existing `$HMMLOC_FB/boreas-vpr-dump/dump/` (no name clash), then in
`hmmloc/data.py` add, BEFORE any run and in a pre-registration commit:

```python
TRAV_QUERIES_G1 = {  # G1 confirmation set (02/12, PROTOCOL v6): Boreas Road Trip full Glen Shields loops, never evaluated;
    # map = boreas-2020-11-26-13-58 (TRAV default). Rule fixed before any run: all 12 full loops of the v6 dump, by name.
    "boreas": ["boreas-2024-12-03-10-24", "boreas-2024-12-03-12-54", "boreas-2024-12-05-14-25", "boreas-2025-01-08-10-59",
               "boreas-2025-01-08-11-22", "boreas-2025-01-08-12-28", "boreas-2025-02-15-16-58", "boreas-2025-02-15-17-19",
               "boreas-2025-02-21-14-51", "boreas-2025-02-22-11-32", "boreas-2025-02-22-12-26", "boreas-2025-09-22-13-16"],
}
# night, partial overlap (27-28 % on route): needs an explicit "off-map" rule (e.g. queries with no positive within dist
# are excluded or scored as off-map) fixed before use:
TRAV_QUERIES_G1_NIGHT = {"boreas": ["boreas-2024-12-23-17-01", "boreas-2024-12-23-17-18"]}
```

`load_traversals("boreas", desc, queries=TRAV_QUERIES_G1["boreas"])` then works unchanged (same meta keys; heading from
trajectory as for the old Boreas). Note the calibration rule `k % calib_every == 0` would mark 4 of the 12 as calibration —
the pre-registration should state whether G1 is test-only (calibration taken from the old 31 sequences instead).
