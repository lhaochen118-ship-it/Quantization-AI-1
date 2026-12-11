# V3.1 PRIORITY ADDENDUM
Read PRIORITY_POLICY.md first; its dispatch rules supersede historical early second-family and baseline GPU launch rules below. Run priority_scheduler.py in addition to original scientific readiness checks. Type 1 first; Type 2 immediately when eligible and slots remain. Preserve original scientific DAG and freeze.

# Quantization AI — Triple Independent Research Handoff V3
Three self-contained clean-room tracks. Do not inspect existing Quantization-AI solutions. Read ORCHESTRATION.md first. Give each Agent only its track folder, root contract and shared scheduler/evidence files. The combined PDF preserves the original two scientific plans and adds REQ; use root V3 schedule instead of any historical dual-only instructions.

01_CDQ: counterfactual differential weight quantization, research/cdq-cleanroom. 23 experiment families / 45 nodes; 244–554 GPU-hours.
02_AKV: key-value error compensation for KV-cache quantization, research/akv-cleanroom. 23 families / 50 nodes; 228–522 GPU-hours.
03_REQ: fixed-k MoE expert substitution and oracle-to-router distillation, research/req-cleanroom. 23 families / 53 nodes; 292–640 GPU-hours. CPU toy confirms oracle capacity, but near-zero learned transfer; must pass actual student gate before scale.
Total 69 experiment families, 148 graph nodes (not GPU sessions), estimated 764–1716 GPU-hours. No new GPU evidence. Resource estimates are conditional and not promises.

job_graph_all.csv: combined scheduling graph, with no cross-track dependencies. Each track graph authoritative. state_template.json: all pending, not results. scheduler_reference.py: readiness checker, not provider integration. gate_evidence_schema.json: reviewed evidence minimum. scheduler_test_log.txt: 13 local unit tests. MANIFEST_SHA256.txt: integrity hashes. Novelty reviews preliminary; publication cannot be guaranteed. No existing repo code inspected or modified.

REQ wave split: read 03_REQ/KE_HOACH_HAI_DOT.md, DOT_1_JOBS.csv, DOT_2_JOBS.csv and GATE_DOT_1_TO_DOT_2.csv. These are views of the unchanged authoritative DAG.
