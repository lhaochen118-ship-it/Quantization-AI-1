"""W0-03 A00 — SOQ Mathematical Symmetry Catalogue (gate A-G0). CPU, float64 reference networks.

Not an LLM experiment. Verifies exact function-preserving permutations on small reference networks and
whether they change groupwise quantization error (group axis = input dimension of a linear layer, the
GPTQ/AWQ convention: one scale per (output row, group of `g` consecutive input columns)).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import numpy as np
import torch
from qv02.evidence import run_dir, write_manifest, write_gate
from qv02.lm import rtn, dequant_groups

torch.set_default_dtype(torch.float64)
G = torch.Generator().manual_seed(0)
TOL = 1e-10  # float64 parity tolerance (summation-order rounding only)


def rnd(*s, scale=1.0):
    return torch.randn(*s, generator=G) * scale


def silu(x):
    return x * torch.sigmoid(x)


def maxdiff(a, b):
    return float((a - b).abs().max())


# ---------------------------------------------------------------- TC-A00-01
def tc01():
    d, h = 32, 64
    W1, b1, W2, b2 = rnd(h, d), rnd(h), rnd(d, h), rnd(d)
    x = rnd(100, d)
    f = lambda W1, b1, W2: (torch.relu(x @ W1.T + b1) @ W2.T) + b2
    P = torch.randperm(h, generator=G)
    pos = maxdiff(f(W1, b1, W2), f(W1[P], b1[P], W2[:, P]))
    neg = maxdiff(f(W1, b1, W2), f(W1[P], b1[P], W2))  # forgot inverse on W2
    return {"invariance_maxdiff": pos, "negative_control_maxdiff": neg, "passed": pos < TOL and neg > 1e-3}


# ---------------------------------------------------------------- TC-A00-02
def tc02():
    d, h = 32, 64
    Wg, Wu, Wd = rnd(h, d), rnd(h, d), rnd(d, h)
    x = rnd(100, d)
    f = lambda Wg, Wu, Wd: (silu(x @ Wg.T) * (x @ Wu.T)) @ Wd.T
    P = torch.randperm(h, generator=G)
    P2 = torch.randperm(h, generator=G)
    pos = maxdiff(f(Wg, Wu, Wd), f(Wg[P], Wu[P], Wd[:, P]))
    neg = maxdiff(f(Wg, Wu, Wd), f(Wg[P], Wu[P2], Wd[:, P]))  # unpaired gate/up permutation
    return {"invariance_maxdiff": pos, "negative_control_maxdiff": neg, "passed": pos < TOL and neg > 1e-3}


# ---------------------------------------------------------------- attention helpers (RoPE, GQA)
def rope(x, pos, base=10000.0):
    """HF rotate_half convention: dim i paired with i + dh/2. x: [T, H, dh]."""
    dh = x.shape[-1]
    inv = 1.0 / base ** (torch.arange(0, dh, 2, dtype=torch.float64) / dh)
    ang = pos[:, None] * inv[None]                    # [T, dh/2]
    cos = torch.cat([ang.cos(), ang.cos()], -1)[:, None]
    sin = torch.cat([ang.sin(), ang.sin()], -1)[:, None]
    x1, x2 = x[..., : dh // 2], x[..., dh // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def attn(x, Wq, Wk, Wv, Wo, nh, nkv, dh, use_rope=True):
    T = x.shape[0]
    q = (x @ Wq.T).view(T, nh, dh)
    k = (x @ Wk.T).view(T, nkv, dh)
    v = (x @ Wv.T).view(T, nkv, dh)
    pos = torch.arange(T, dtype=torch.float64)
    if use_rope:
        q, k = rope(q, pos), rope(k, pos)
    rep = nh // nkv
    k = k.repeat_interleave(rep, 1)
    v = v.repeat_interleave(rep, 1)
    s = torch.einsum("thd,shd->hts", q, k) / dh ** 0.5
    s = s + torch.triu(torch.full((T, T), float("-inf")), 1)
    o = torch.einsum("hts,shd->thd", torch.softmax(s, -1), v).reshape(T, nh * dh)
    return o @ Wo.T


def head_rows(W, perm, dh):
    return torch.cat([W[p * dh:(p + 1) * dh] for p in perm.tolist()])


def head_cols(W, perm, dh):
    return torch.cat([W[:, p * dh:(p + 1) * dh] for p in perm.tolist()], 1)


# ---------------------------------------------------------------- TC-A00-03
def tc03():
    d, nh, dh = 48, 6, 8
    Wq, Wk, Wv, Wo = rnd(nh * dh, d), rnd(nh * dh, d), rnd(nh * dh, d), rnd(d, nh * dh)
    x = rnd(12, d)
    ref = attn(x, Wq, Wk, Wv, Wo, nh, nh, dh)
    P = torch.randperm(nh, generator=G)
    pos = maxdiff(ref, attn(x, head_rows(Wq, P, dh), head_rows(Wk, P, dh), head_rows(Wv, P, dh), head_cols(Wo, P, dh), nh, nh, dh))
    neg = maxdiff(ref, attn(x, head_rows(Wq, P, dh), Wk, Wv, Wo, nh, nh, dh))  # permute only Q
    # V-internal dim permutation (within head) with matching o_proj columns: also exact
    Pv = torch.cat([h * dh + torch.randperm(dh, generator=G) for h in range(nh)])
    posv = maxdiff(ref, attn(x, Wq, Wk, Wv[Pv], Wo[:, Pv], nh, nh, dh))
    return {"head_perm_maxdiff": pos, "q_only_negative_maxdiff": neg, "v_dim_perm_maxdiff": posv,
            "passed": pos < TOL and posv < TOL and neg > 1e-3}


# ---------------------------------------------------------------- TC-A00-04
def tc04():
    d, nh, nkv, dh = 48, 8, 2, 8
    rep = nh // nkv
    Wq, Wk, Wv, Wo = rnd(nh * dh, d), rnd(nkv * dh, d), rnd(nkv * dh, d), rnd(d, nh * dh)
    x = rnd(12, d)
    ref = attn(x, Wq, Wk, Wv, Wo, nh, nkv, dh)
    out = {}
    # valid: permute KV heads and move their query groups with them; permute queries within groups
    Pkv = torch.tensor([1, 0])
    qperm = torch.cat([g * rep + torch.randperm(rep, generator=G) for g in Pkv.tolist()])
    out["gqa_valid_maxdiff"] = maxdiff(ref, attn(x, head_rows(Wq, qperm, dh), head_rows(Wk, Pkv, dh), head_rows(Wv, Pkv, dh),
                                                 head_cols(Wo, qperm, dh), nh, nkv, dh))
    # invalid: permute KV heads but leave query groups in place
    out["gqa_invalid_kv_only_maxdiff"] = maxdiff(ref, attn(x, Wq, head_rows(Wk, Pkv, dh), head_rows(Wv, Pkv, dh), Wo, nh, nkv, dh))
    # invalid: swap one query head across groups (with o_proj) without moving KV
    qbad = torch.arange(nh); qbad[[0, rep]] = qbad[[rep, 0]]
    out["gqa_invalid_cross_group_maxdiff"] = maxdiff(ref, attn(x, head_rows(Wq, qbad, dh), Wk, Wv, head_cols(Wo, qbad, dh), nh, nkv, dh))
    # RoPE: permuting Q/K dims inside a head breaks RoPE pairing/frequency -> invalid
    pin = torch.randperm(dh, generator=G)
    Pin_q = torch.cat([h * dh + pin for h in range(nh)]); Pin_k = torch.cat([h * dh + pin for h in range(nkv)])
    out["rope_qk_intra_head_perm_maxdiff"] = maxdiff(ref, attn(x, Wq[Pin_q], Wk[Pin_k], Wv, Wo, nh, nkv, dh))
    # ...but without RoPE the same intra-head Q/K permutation is exact (shows RoPE is the obstruction)
    ref_nr = attn(x, Wq, Wk, Wv, Wo, nh, nkv, dh, use_rope=False)
    out["no_rope_qk_intra_head_perm_maxdiff"] = maxdiff(ref_nr, attn(x, Wq[Pin_q], Wk[Pin_k], Wv, Wo, nh, nkv, dh, use_rope=False))
    # RoPE-compatible: swapping whole RoPE pairs is NOT allowed (different frequencies); a 2x2 rotation within each
    # pair commutes with RoPE (continuous symmetry, not a permutation) -> record as exact but out of SOQ-perm scope
    th = rnd(dh // 2)
    def rot_pairs(W, nheads):
        W = W.clone().view(nheads, dh, -1)
        a, b = W[:, : dh // 2].clone(), W[:, dh // 2:].clone()
        c, s = th.cos()[None, :, None], th.sin()[None, :, None]
        W[:, : dh // 2], W[:, dh // 2:] = c * a - s * b, s * a + c * b
        return W.view(nheads * dh, -1)
    out["rope_pair_rotation_maxdiff"] = maxdiff(ref, attn(x, rot_pairs(Wq, nh), rot_pairs(Wk, nkv), Wv, Wo, nh, nkv, dh))
    out["passed"] = (out["gqa_valid_maxdiff"] < TOL and out["gqa_invalid_kv_only_maxdiff"] > 1e-3
                     and out["gqa_invalid_cross_group_maxdiff"] > 1e-3 and out["rope_qk_intra_head_perm_maxdiff"] > 1e-3
                     and out["no_rope_qk_intra_head_perm_maxdiff"] < TOL)
    return out


# ---------------------------------------------------------------- TC-A00-05
def gq_err(W, bits, g):
    Q, S, Z = rtn(W, bits, g)
    return float(((W - dequant_groups(Q, S, Z, g)) ** 2).sum())


def tc05():
    """Hidden-channel permutation P of a gated MLP: gate/up rows permute (groups along input dim d are untouched ->
    error is permutation-EQUIVARIANT, identical total), down_proj columns permute (its group axis!) -> error changes."""
    d, h, g, bits = 256, 1024, 128, 4
    res = {}
    for regime in ("iid_gaussian", "heterogeneous_columns"):
        Wg, Wu = rnd(h, d), rnd(h, d)
        if regime == "iid_gaussian":
            Wd = rnd(d, h)
        else:  # hidden channels with heavy-tailed magnitude spread (as seen in real down_proj inputs)
            colscale = torch.exp(rnd(h) * 1.0)
            Wd = rnd(d, h) * colscale[None]
        base_up, base_down = gq_err(Wu, bits, g), gq_err(Wd, bits, g)
        perm_up, perm_down = [], []
        for _ in range(32):
            P = torch.randperm(h, generator=G)
            perm_up.append(gq_err(Wu[P], bits, g))
            perm_down.append(gq_err(Wd[:, P], bits, g))
        # one cheap predeclared ordering: sort hidden channels by down_proj column norm
        Ps = torch.argsort(Wd.norm(dim=0))
        sorted_down = gq_err(Wd[:, Ps], bits, g)
        res[regime] = {"gate_up_identity_err": base_up, "gate_up_perm_err_max_absdiff": max(abs(e - base_up) for e in perm_up),
                       "down_identity_err": base_down, "down_random_perm_err": {"min": min(perm_down), "median": float(np.median(perm_down)), "max": max(perm_down)},
                       "down_sorted_by_colnorm_err": sorted_down, "down_sorted_rel_change": sorted_down / base_down - 1}
    het = res["heterogeneous_columns"]
    res["passed"] = (all(r["gate_up_perm_err_max_absdiff"] < 1e-9 * r["gate_up_identity_err"] for k, r in res.items() if isinstance(r, dict))
                     and het["down_sorted_rel_change"] < -0.05)
    return res


def main():
    d = run_dir("A00")
    write_manifest(d, "A00", [], {"dtype": "float64", "tol": TOL, "seed": 0, "quant": "RTN asym minmax, fp16 scales, group along input dim"})
    R = {"TC-A00-01": tc01(), "TC-A00-02": tc02(), "TC-A00-03": tc03(), "TC-A00-04": tc04(), "TC-A00-05": tc05()}
    os.makedirs(os.path.join(d, "invariance_tests"), exist_ok=True)
    json.dump(R, open(os.path.join(d, "invariance_tests", "results.json"), "w"), indent=1)
    import shutil
    shutil.copy(__file__, os.path.join(d, "toy_reference.py"))
    descs = {"TC-A00-01": "MLP hidden permutation exact; missing inverse is a failing control",
             "TC-A00-02": "gated MLP paired gate/up permutation exact; unpaired permutation fails",
             "TC-A00-03": "MHA head permutation (Q,K,V rows + o_proj cols) exact; Q-only permutation fails; V intra-head perm exact",
             "TC-A00-04": "GQA group-consistent KV+query permutation exact; invalid mappings rejected; RoPE forbids intra-head Q/K perms",
             "TC-A00-05": "exact permutation changes groupwise quant error only on the grouped (input) axis; gate/up error invariant"}
    crit = [{"id": k, "desc": descs[k], "passed": bool(v["passed"])} for k, v in R.items()]
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    write_gate(d, "A00", "A-G0 — candidate exact symmetry exists", status, crit, R,
               "Exactness verified in float64 vs tolerance 1e-10 with negative controls. The quantization-relevant symmetry is "
               "the hidden-channel permutation acting on down_proj input columns (and head/V-dim permutations acting on o_proj "
               "input columns). Gate/up rows are NOT affected (groups run along their input dim), so any SOQ gain must come from "
               "the down_proj/o_proj group axis. With iid weights the effect is noise-level; it is material only when column "
               "magnitudes are heterogeneous — whether real LLM weights are such is for A01/A02 to measure.",
               ["invariance_tests/results.json", "toy_reference.py", "SOQ_SYMMETRY_THEORY.md"])
    write_theory(d, R)
    with open(os.path.join(d, "A00_GATE.md"), "w") as f:
        f.write(f"# A00 gate A-G0 — {status}\n\n")
        for c in crit:
            f.write(f"- {c['id']}: {'PASS' if c['passed'] else 'FAIL'} — {c['desc']}\n")
        f.write("\n```json\n" + json.dumps(R["TC-A00-05"], indent=1) + "\n```\n")
    print(status)
    print(json.dumps(R, indent=1))


def write_theory(d, R):
    het = R["TC-A00-05"]["heterogeneous_columns"]; iid = R["TC-A00-05"]["iid_gaussian"]
    txt = f"""# SOQ symmetry theory (A00)

Notation: linear y = W x, W in R^(out x in). Groupwise quantization (GPTQ/AWQ convention) assigns one (scale, zero)
to each (row r, group G_k = columns [k g, (k+1) g)). Permutation matrices P are orthogonal, P^T = P^-1.

## S1 Hidden-channel permutation of an MLP (TC-A00-01)
f(x) = W2 s(W1 x + b1) + b2 with elementwise s. For permutation P: s(P z) = P s(z) (elementwise maps commute with
permutations). Hence (W2 P^T) s(P W1 x + P b1) = W2 P^T P s(W1 x + b1) = f(x). Exact. Numerically: max diff
{R['TC-A00-01']['invariance_maxdiff']:.2e} (float64); control without inverse: {R['TC-A00-01']['negative_control_maxdiff']:.2e}.

## S2 Gated MLP (SwiGLU) (TC-A00-02)
f(x) = W_d (silu(W_g x) * (W_u x)). Elementwise product commutes with a *shared* P: (P a)*(P b) = P (a*b).
So (W_d P^T, P W_g, P W_u) is exact; independent P_g != P_u is not (control maxdiff {R['TC-A00-02']['negative_control_maxdiff']:.2e}).

## S3 Attention heads (TC-A00-03)
MHA output = W_o concat_h(Attn(Q_h, K_h, V_h)). A head permutation pi applied jointly to the row blocks of W_q, W_k,
W_v and the column blocks of W_o is exact (heads are independent and the concat is permuted then undone). Inside a
head, the value dimension can be permuted with the matching o_proj columns (V_h P, W_o blockdiag(P^T)). Exact:
{R['TC-A00-03']['head_perm_maxdiff']:.2e}; V-dim {R['TC-A00-03']['v_dim_perm_maxdiff']:.2e}; Q-only control {R['TC-A00-03']['q_only_negative_maxdiff']:.2e}.

## S4 GQA and RoPE (TC-A00-04)
With n_kv KV heads each shared by a fixed group of n_h/n_kv query heads, a valid permutation must (i) permute KV heads
by sigma and move the corresponding query groups to sigma's positions, (ii) optionally permute query heads within a
group; o_proj column blocks follow the query permutation. Valid: {R['TC-A00-04']['gqa_valid_maxdiff']:.2e}; KV-only
{R['TC-A00-04']['gqa_invalid_kv_only_maxdiff']:.2e} and cross-group {R['TC-A00-04']['gqa_invalid_cross_group_maxdiff']:.2e} are rejected.
RoPE pairs dims (i, i+dh/2) with frequency theta_i, distinct per i. score = q^T R_(n-m) k with R block-rotations;
a dim permutation P is admissible only if P^T R_t P = R_t for all t, which forces P = I on Q/K dims (distinct
frequencies; swapping within a pair flips the rotation sign). Measured: intra-head Q/K permutation under RoPE breaks
the function ({R['TC-A00-04']['rope_qk_intra_head_perm_maxdiff']:.2e}) but is exact without RoPE
({R['TC-A00-04']['no_rope_qk_intra_head_perm_maxdiff']:.2e}). A per-pair 2x2 rotation applied to both Q and K commutes with
RoPE (2-D rotations commute) and is exact ({R['TC-A00-04']['rope_pair_rotation_maxdiff']:.2e}) — a continuous symmetry,
outside the permutation-only SOQ scope (close to rotation-based prior art; see Z01).

## S5 Which symmetries move quantization groups (TC-A00-05)
Groups run along a layer's INPUT axis. A hidden permutation P permutes ROWS of W_g, W_u (output axis): each row's
groups are untouched, so the total error is identical (equivariant) — measured max |delta| =
{max(het['gate_up_perm_err_max_absdiff'], iid['gate_up_perm_err_max_absdiff']):.2e}. It permutes COLUMNS of W_d (input axis)
-> changes which hidden channels share a scale -> changes error. Same for head/V-dim permutations on W_o columns.
Synthetic W4 g128 results (RTN, squared error):
- iid Gaussian W_d: identity {iid['down_identity_err']:.4g}; 32 random perms min/median/max {iid['down_random_perm_err']['min']:.4g}/{iid['down_random_perm_err']['median']:.4g}/{iid['down_random_perm_err']['max']:.4g}; norm-sorted {iid['down_sorted_by_colnorm_err']:.4g} ({100*iid['down_sorted_rel_change']:.1f}%).
- heterogeneous column magnitudes (log-normal sigma=1): identity {het['down_identity_err']:.4g}; random min/median/max {het['down_random_perm_err']['min']:.4g}/{het['down_random_perm_err']['median']:.4g}/{het['down_random_perm_err']['max']:.4g}; norm-sorted {het['down_sorted_by_colnorm_err']:.4g} ({100*het['down_sorted_rel_change']:.1f}%).
No inference op is added: the permutation is absorbed into stored weights (W_g, W_u rows and W_d columns are simply
stored in the new order); bytes are unchanged.

## Caveats (carry into A01/A02/Z04)
- Weight-space MSE is a proxy; GPTQ error-feedback and activation-aware objectives may absorb much of the gain.
- Grouping channels by magnitude is closely related to reorder-based methods (e.g. RPTQ / channel reordering with
  act-order); novelty must be settled in Z01/Z04 before GPU spend.
- The effect size depends on real weight/activation heterogeneity, which this toy does not establish.
"""
    open(os.path.join(d, "SOQ_SYMMETRY_THEORY.md"), "w").write(txt)


if __name__ == "__main__":
    main()
