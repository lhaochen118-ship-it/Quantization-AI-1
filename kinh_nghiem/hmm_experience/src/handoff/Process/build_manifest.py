#!/usr/bin/env python3
"""Manifest of the hand-off snapshot (Ops Plan §7.2 'Process/ — manifest/link tới code, config, script, registry và
output nhỏ'; no copies of canonical sources, only paths + SHA-256 + commit).
Usage: python3 handoff/Process/build_manifest.py  -> handoff/Process/MANIFEST.md"""
import os, hashlib, subprocess, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
g = lambda *a: subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()[:16]
GROUPS = [
    ("Ghi chép nghiên cứu (nguồn chuẩn)", ["research/STATE.md", "research/MASTER_PLAN.md", "research/FINDINGS.md",
      "research/ISSUES.md", "research/DECISIONS.md", "research/HYPOTHESES.md", "research/PROTOCOL.md", "research/THEORY.md",
      "research/NOVELTY.md", "research/LITERATURE.md", "research/DATASETS.md", "AGENTS.md"]),
    ("Registry", ["research/registry/runs.jsonl"]),
    ("Code lõi và test", sorted(glob.glob("hmmloc/*.py", root_dir=ROOT)) + sorted(glob.glob("hmmloc/exp/*.py", root_dir=ROOT)) + ["tests/test_hmm_core.py", "tests/test_forward_bitwise.py", "tests/_forward_ref.py", "tests/test_e52.py"]),
    ("Kaggle runner và lập lịch", ["kaggle/cpu/build_cpu.py"] + sorted(glob.glob("kaggle/l4x4/*.py", root_dir=ROOT)) +
      sorted(glob.glob("research/sched/*.py", root_dir=ROOT)) + ["research/merge_remote_runs.py"]),
    ("Script sinh bảng", sorted(glob.glob("research/make_*.py", root_dir=ROOT)) + ["research/stats_holm.py", "research/handoff_v4/make_all_results.py"]),
    ("Chiến lược và báo cáo", ["research/reports/CHIEN_LUOC_CHIA_VIEC.md", "research/reports/CHIEN_LUOC_TOI_UU_GPU_L4x4.md",
      "research/reports/ENGINEERING_LESSONS.md", "research/reports/HUONG_DAN_L4x4.md", "research/reports/NEW_DATASETS_TABLE.md",
      "research/reports/OFFLINE_TABLE.md", "research/reports/NATIVE_RES_TABLE.md", "research/reports/RESULTS_TABLES.md",
      "research/reports/HOLM.md", "research/reports/RUN_REPORT.md"]),
    ("Bộ bàn giao v8 (04/12, một file)", ["READ_ME_FIRST.md", "handoff/HANDOFF_V8.md", "handoff/HANDOFF_V8.pdf", "ke_hoach/BAO_CAO_V9.md"] +
      ["handoff/Process/OPERATING_GUIDE.md", "handoff/Process/RESOURCE_LEDGER.md"]),
    ("Báo cáo cuối và báo cáo đợt 30/11", sorted(glob.glob("research/final/*.md", root_dir=ROOT)) +
      ["research/reports/" + f for f in ("W3_STATS_E52.md", "W3_STATS_E52.json", "E44_V2_GEOMETRY.md", "FAMILY_CONTRASTS.md",
       "FAMILY_CONTRASTS_E52.md", "E38_SELECTOR_TABLE.md", "PHASE_A_STATISTICAL_AUDIT.md", "H27_REGIME_PREDICTION.md",
       "E37_OFFLINE_RECOUNT.md", "B1_PRECHECK_COMPLEMENTARITY.md", "E38_RESELECT.json", "e41_regime_descriptors.json")]),
    ("Phân tích và gộp đợt", sorted(glob.glob("research/audit/*.py", root_dir=ROOT)) + sorted(glob.glob("research/sched/waves/*", root_dir=ROOT)) +
      ["research/sched/gpu_ledger.jsonl", "research/sched/observed.jsonl", "research/registry/overlay.jsonl"]),
    ("Tài liệu gốc của người dùng", ["research/tai_lieu_goc/HMM_Master_Research_Plan_v2.0_Integrated.pdf",
      "research/tai_lieu_goc/HMM_Operations_Plan_v1.3_Idea_Bank.pdf", "research/tai_lieu_goc/HMM_Core_Localization_Master_Execution_Plan_v1.0.pdf", "Research Workflow (1).pdf", "hmm_datasets_environment_summary(1).pdf"]),
]
reg = [json.loads(l) for l in open(os.path.join(ROOT, "research/registry/runs.jsonl"))]
out = ["# Manifest của snapshot bàn giao", "",
       f"*Sinh bởi `handoff/Process/build_manifest.py`. HEAD lúc sinh: `{g('rev-parse', '--short', 'HEAD')}` trên nhánh `{g('rev-parse', '--abbrev-ref', 'HEAD')}`. "
       f"SHA-256 (16 ký tự đầu) để kiểm tra không ai sửa nguồn chuẩn sau bàn giao. Không chứa bản sao nguồn chuẩn.*", "",
       f"Registry: {len(reg)} run ({sum(r.get('status') == 'ok' for r in reg)} ok); run cuối `{reg[-1]['run_id']}`; "
       f"{len(os.listdir(os.path.join(ROOT, 'research/runs')))} thư mục run.", ""]
for title, files in GROUPS:
    out += [f"## {title}", "", "| File | SHA-256 (16) | Byte |", "|---|---|---|"]
    for f in files:
        if os.path.exists(os.path.join(ROOT, f)):
            out.append(f"| `{f}` | `{sha(f)}` | {os.path.getsize(os.path.join(ROOT, f))} |")
    out.append("")
out += ["## Dữ liệu ngoài repo (Kaggle, owner acc21)", "", "| Dataset | Vai trò | Ghi chú |", "|---|---|---|",
        "| `hmm-featbank-v4` (public, v2, 341 file, 29/11) | native NetVLAD/CosPlace, QUT/Brisbane (k13), KITTI (k14), SALAD, JIST | kiểm số file 341/341 |",
        "| `vpr-descriptor-dumps` (public) | 6 descriptor × Nordland/RobotCar/CMU/MSLS (322 px) | |",
        "| `hmm-featbank-extra` (public) | k01 nordseg, k02–k04 4Seasons | |",
        "| `hmm-seqvlad-frames` (public) | SeqVLAD per-frame | `seqvlad_raw` chỉ ở output kernel k12 |",
        "| `{boreas,nclt,stlucia,oxford-robotcar}-vpr-dump` (public) | dataset held-out | |",
        "| `vpr-descriptor-weights`, `bundle` | trọng số model (GPU) | |",
        "| ảnh gốc: `nordland-full-47-6gb`, `robotcar-seasons-v2`, `extended-cmu-seasons(-2)`, `4seasons`, `vpr-qut-gardenspoint-southbank`, `vpr-brisbane-6times-frames` | chỉ cần cho GPU | |", ""]
open(os.path.join(ROOT, "handoff", "Process", "MANIFEST.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out[:8]))
