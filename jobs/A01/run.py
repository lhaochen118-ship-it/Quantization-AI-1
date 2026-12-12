"""W1-04 A01 — SOQ Architecture-Specific Exact Symmetry Tests (gate A1). Real Qwen2.5 weights, float64, CPU.

Symmetries tested on the actual HF Qwen2 module graph (GQA, RoPE, RMSNorm, q/k/v bias, tied embeddings):
  S-MLP   hidden-channel permutation (gate/up rows, down cols)            -> moves down_proj groups
  S-HEAD  GQA-consistent head permutation (q,k,v rows+bias, o cols)       -> moves o_proj groups (by whole heads)
  S-VDIM  intra-head V-dim permutation per KV head (v rows, o cols of group)-> moves o_proj groups (within heads)
  S-RES   residual-stream permutation (embedding cols, all RMSNorm gamma,
          q/k/v/gate/up input cols, o/down output rows)                  -> moves q/k/v/gate/up groups
Invalid controls must FAIL: unpaired gate/up, KV-only head perm, cross-group query perm, intra-head Q/K perm
(RoPE), residual perm without gamma.
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch
from qv02 import lm
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file

MODEL = os.environ.get("A01_MODEL", "Qwen__Qwen2.5-0.5B")
TOL = 1e-8          # float64 max |dlogit| for a valid transform (summation-order rounding only)
NORM64 = os.environ.get("A01_NORM64") == "1"
BREAK = 1e-2        # an invalid control must move logits by more than this
G = torch.Generator().manual_seed(0)


def rp(n):
    return torch.randperm(n, generator=G)


class Arch:
    def __init__(self, model):
        c = model.config
        self.m = model
        self.nh, self.nkv = c.num_attention_heads, c.num_key_value_heads
        self.dh = c.hidden_size // self.nh
        self.rep = self.nh // self.nkv
        self.d, self.h = c.hidden_size, c.intermediate_size


def rows(lin, P, bias=True):
    lin.weight.data = lin.weight.data[P].contiguous()
    if bias and lin.bias is not None:
        lin.bias.data = lin.bias.data[P].contiguous()


def cols(lin, P):
    lin.weight.data = lin.weight.data[:, P].contiguous()


def blocks(perm, size):
    return torch.cat([torch.arange(p * size, (p + 1) * size) for p in perm.tolist()])


def inv(P):
    return torch.argsort(P)


# ---------------------------------------------------------------- transforms (each returns its inverse closure)
def t_mlp(A, li, P, P_up=None):
    mlp = A.m.model.layers[li].mlp
    Pu = P if P_up is None else P_up
    rows(mlp.gate_proj, P); rows(mlp.up_proj, Pu); cols(mlp.down_proj, P)
    return lambda: (rows(mlp.gate_proj, inv(P)), rows(mlp.up_proj, inv(Pu)), cols(mlp.down_proj, inv(P)))


def t_head(A, li, kv_perm, q_perm, move_kv=True):
    at = A.m.model.layers[li].self_attn
    Rq, Rkv = blocks(q_perm, A.dh), blocks(kv_perm, A.dh)
    rows(at.q_proj, Rq); cols(at.o_proj, Rq)
    if move_kv:
        rows(at.k_proj, Rkv); rows(at.v_proj, Rkv)

    def undo():
        rows(at.q_proj, inv(Rq)); cols(at.o_proj, inv(Rq))
        if move_kv:
            rows(at.k_proj, inv(Rkv)); rows(at.v_proj, inv(Rkv))
    return undo


def gqa_valid_perm(A):
    kv = rp(A.nkv)
    q = torch.cat([g * A.rep + rp(A.rep) for g in kv.tolist()])
    return kv, q


def t_vdim(A, li, ps):
    """ps[j]: permutation of dh for KV head j; o_proj columns of every query head in group j follow it."""
    at = A.m.model.layers[li].self_attn
    Rv = torch.cat([j * A.dh + ps[j] for j in range(A.nkv)])
    Ro = torch.cat([qh * A.dh + ps[qh // A.rep] for qh in range(A.nh)])
    rows(at.v_proj, Rv); cols(at.o_proj, Ro)
    return lambda: (rows(at.v_proj, inv(Rv)), cols(at.o_proj, inv(Ro)))


def t_qk_intra(A, li, p):
    at = A.m.model.layers[li].self_attn
    Rq = torch.cat([qh * A.dh + p for qh in range(A.nh)]); Rk = torch.cat([j * A.dh + p for j in range(A.nkv)])
    rows(at.q_proj, Rq); rows(at.k_proj, Rk)
    return lambda: (rows(at.q_proj, inv(Rq)), rows(at.k_proj, inv(Rk)))


def norms(A):
    out = [A.m.model.norm]
    for L in A.m.model.layers:
        out += [L.input_layernorm, L.post_attention_layernorm]
    return out


def t_residual(A, R, with_gamma=True):
    m = A.m
    emb = m.model.embed_tokens
    tied = m.lm_head.weight.data_ptr() == emb.weight.data_ptr()

    def apply(R):
        emb.weight.data = emb.weight.data[:, R].contiguous()
        if tied:
            m.lm_head.weight = emb.weight
        else:
            m.lm_head.weight.data = m.lm_head.weight.data[:, R].contiguous()
        if with_gamma:
            for n in norms(A):
                n.weight.data = n.weight.data[R].contiguous()
        for L in m.model.layers:
            at, mlp = L.self_attn, L.mlp
            for lin in (at.q_proj, at.k_proj, at.v_proj, mlp.gate_proj, mlp.up_proj):
                cols(lin, R)
            rows(at.o_proj, R, bias=True); rows(mlp.down_proj, R, bias=True)
    apply(R)
    return lambda: apply(inv(R))


# ---------------------------------------------------------------- harness
@torch.no_grad()
def logits(A, x):
    return A.m(x).logits


def check(A, x, ref, fn):
    undo = fn()
    out = logits(A, x)
    undo()
    back = logits(A, x)
    return float((out - ref).abs().max()), float((back - ref).abs().max())


def grp_err(W, bits=4, g=128):
    Q, S, Z = lm.rtn(W, bits, g)
    return float(((W.float() - lm.dequant_groups(Q, S, Z, g)) ** 2).sum())


def main():
    d = run_dir("A01")
    path = lm.find_dir(MODEL)
    rev = open(os.path.join(path, "REVISION")).read().strip() if os.path.exists(os.path.join(path, "REVISION")) else None
    files = {f: sha256_file(os.path.join(path, f)) for f in sorted(os.listdir(path)) if os.path.isfile(os.path.join(path, f))}
    write_manifest(d, "A01", ["Z00", "A00"], {"model": MODEL, "norm64_diagnostic": NORM64, "dtype": "float64", "tol": TOL, "break": BREAK, "seed": 0},
                   {"model_revision": rev, "model_file_sha256": files})
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if NORM64:
        # Diagnostic (declared after run 1 FAILED TC-A01-04 at 2.5e-5): HF Qwen2RMSNorm upcasts to float32 internally,
        # so in a float64 model the variance sum is float32 and summation order (permuted) changes rounding.
        # Hypothesis: with the norm computed in float64 the residual permutation is exact to 1e-8.
        from transformers.models.qwen2 import modeling_qwen2 as mq
        def fwd(self, h):
            var = h.pow(2).mean(-1, keepdim=True)
            return self.weight * (h * torch.rsqrt(var + self.variance_epsilon))
        mq.Qwen2RMSNorm.forward = fwd
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float64, attn_implementation="eager").eval()
    A = Arch(model)
    text = ("The quick brown fox jumps over the lazy dog. Quantization maps real-valued weights to a small set of codes; "
            "group-wise schemes share one scale per group of consecutive input channels. ") * 3
    x = tok(text, return_tensors="pt").input_ids[:, :96]
    ref = logits(A, x)
    R, L = {}, list(range(len(model.model.layers)))
    t0 = time.time()
    # TC-A01-01 MLP / gated MLP parity (all layers simultaneously)
    def all_mlp():
        us = [t_mlp(A, li, rp(A.h)) for li in L]
        return lambda: [u() for u in reversed(us)]
    def mlp_unpaired():
        return t_mlp(A, 3, rp(A.h), rp(A.h))
    R["mlp_valid"] = check(A, x, ref, all_mlp)
    R["mlp_unpaired_control"] = check(A, x, ref, mlp_unpaired)
    # TC-A01-02 attention head + V-dim permutation
    def all_heads():
        us = [t_head(A, li, *gqa_valid_perm(A)) for li in L]
        return lambda: [u() for u in reversed(us)]
    def all_vdim():
        us = [t_vdim(A, li, [rp(A.dh) for _ in range(A.nkv)]) for li in L]
        return lambda: [u() for u in reversed(us)]
    R["head_valid"] = check(A, x, ref, all_heads)
    R["vdim_valid"] = check(A, x, ref, all_vdim)
    # TC-A01-03 GQA invalid controls
    R["gqa_kv_only_control"] = check(A, x, ref, lambda: t_head(A, 3, torch.tensor([1, 0]), torch.arange(A.nh)))
    qbad = torch.arange(A.nh); qbad[[0, A.rep]] = qbad[[A.rep, 0]]
    R["gqa_cross_group_control"] = check(A, x, ref, lambda: t_head(A, 3, torch.arange(A.nkv), qbad, move_kv=False))
    # TC-A01-04 RoPE / RMSNorm / residual / tied weights
    R["rope_qk_intra_head_control"] = check(A, x, ref, lambda: t_qk_intra(A, 3, rp(A.dh)))
    Rres = rp(A.d)
    R["residual_valid"] = check(A, x, ref, lambda: t_residual(A, Rres))
    R["residual_without_gamma_control"] = check(A, x, ref, lambda: t_residual(A, Rres, with_gamma=False))
    # composition of all valid symmetries at once
    def everything():
        us = [t_residual(A, rp(A.d))]
        us += [t_mlp(A, li, rp(A.h)) for li in L] + [t_head(A, li, *gqa_valid_perm(A)) for li in L]
        us += [t_vdim(A, li, [rp(A.dh) for _ in range(A.nkv)]) for li in L]
        return lambda: [u() for u in reversed(us)]
    R["composed_valid"] = check(A, x, ref, everything)
    T = time.time() - t0
    valid = ["mlp_valid", "head_valid", "vdim_valid", "residual_valid", "composed_valid"]
    ctrls = ["mlp_unpaired_control", "gqa_kv_only_control", "gqa_cross_group_control", "rope_qk_intra_head_control", "residual_without_gamma_control"]
    restored = all(v[1] < TOL for v in R.values())
    # TC-A01-05 inference graph & bytes + group effect on real weights
    struct = [(n, type(mm).__name__) for n, mm in model.named_modules()]
    shapes = {n: tuple(p.shape) for n, p in model.named_parameters()}
    undo = everything()
    struct2 = [(n, type(mm).__name__) for n, mm in model.named_modules()]
    shapes2 = {n: tuple(p.shape) for n, p in model.named_parameters()}
    undo()
    graph_same = struct == struct2 and shapes == shapes2
    gs = 128
    divisible = all(lin.in_features % gs == 0 for Lr in model.model.layers for lin in
                    (Lr.self_attn.q_proj, Lr.self_attn.o_proj, Lr.mlp.down_proj, Lr.mlp.gate_proj))
    eff = []
    for li in (0, 6, 12, 18, 23):
        Wd = model.model.layers[li].mlp.down_proj.weight.data
        Wo = model.model.layers[li].self_attn.o_proj.weight.data
        Wq = model.model.layers[li].self_attn.q_proj.weight.data
        Ps = torch.argsort(Wd.norm(dim=0))
        Pr = rp(A.h)
        Rr = torch.argsort(Wq.norm(dim=0))
        eff.append({"layer": li, "down_identity": grp_err(Wd), "down_random_perm": grp_err(Wd[:, Pr]),
                    "down_colnorm_sorted": grp_err(Wd[:, Ps]), "q_identity": grp_err(Wq), "q_residual_colnorm_sorted": grp_err(Wq[:, Rr]),
                    "o_identity": grp_err(Wo)})
    for e in eff:
        e["down_sorted_rel"] = e["down_colnorm_sorted"] / e["down_identity"] - 1
        e["down_random_rel"] = e["down_random_perm"] / e["down_identity"] - 1
        e["q_sorted_rel"] = e["q_residual_colnorm_sorted"] / e["q_identity"] - 1
    crit = [
        {"id": "TC-A01-01", "desc": "all-layer paired gate/up/down hidden permutation exact; unpaired control breaks",
         "passed": R["mlp_valid"][0] < TOL and R["mlp_unpaired_control"][0] > BREAK},
        {"id": "TC-A01-02", "desc": "GQA-consistent head permutation and intra-head V-dim permutation exact (all layers)",
         "passed": R["head_valid"][0] < TOL and R["vdim_valid"][0] < TOL},
        {"id": "TC-A01-03", "desc": "invalid GQA mappings (KV-only, cross-group query) break the function",
         "passed": R["gqa_kv_only_control"][0] > BREAK and R["gqa_cross_group_control"][0] > BREAK},
        {"id": "TC-A01-04", "desc": "residual-stream permutation through RMSNorm gamma/tied embedding exact; RoPE intra-head Q/K perm and gamma-less residual perm excluded (break); composition exact; restoration exact",
         "passed": R["residual_valid"][0] < TOL and R["composed_valid"][0] < TOL and R["rope_qk_intra_head_control"][0] > BREAK
         and R["residual_without_gamma_control"][0] > BREAK and restored},
        {"id": "TC-A01-05", "desc": "module graph and parameter shapes unchanged (no runtime op/metadata, identical quantized bytes); group size 128 divides every in_features",
         "passed": graph_same and divisible},
    ]
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    meas = {"max_abs_logit_diff": {k: v[0] for k, v in R.items()}, "restore_diff": {k: v[1] for k, v in R.items()},
            "ref_logit_absmax": float(ref.abs().max()), "seconds": round(T, 1), "group_effect_real_weights_rtn_w4g128": eff}
    os.makedirs(os.path.join(d, "invariance"), exist_ok=True)
    json.dump(meas, open(os.path.join(d, "architecture_invariance_report.json"), "w"), indent=1)
    import shutil
    shutil.copy(__file__, os.path.join(d, "symmetry_registry.py"))
    write_gate(d, "A01", "A1 — exactness", status, crit, meas,
               "Float64 logits of the real model under each transform vs reference; tolerance 1e-8, controls must exceed 1e-2. "
               "The group-effect table is descriptive (weight-space RTN error), not an A02 result.",
               ["architecture_invariance_report.json", "symmetry_registry.py"])
    with open(os.path.join(d, "A01_GATE.md"), "w") as f:
        f.write(f"# A01 gate A1 — {status}\n\nModel {MODEL} rev {rev}, float64, CPU, RMSNorm float64 patch: {NORM64}.\n\n")
        for c in crit:
            f.write(f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}\n")
        f.write("\n| transform | max abs dlogit | after undo |\n|---|---|---|\n")
        for k, v in R.items():
            f.write(f"| {k} | {v[0]:.3e} | {v[1]:.1e} |\n")
        f.write("\nDescriptive: RTN W4 g128 squared weight error, real weights (relative change vs identity)\n\n| layer | down random perm | down colnorm-sorted | q_proj residual colnorm-sorted |\n|---|---|---|---|\n")
        for e in eff:
            f.write(f"| {e['layer']} | {100*e['down_random_rel']:+.2f}% | {100*e['down_sorted_rel']:+.2f}% | {100*e['q_sorted_rel']:+.2f}% |\n")
    print(status, json.dumps(meas["max_abs_logit_diff"], indent=1))


if __name__ == "__main__":
    main()
