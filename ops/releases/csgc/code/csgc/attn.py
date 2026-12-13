"""Reference attention with a per-(query,key) causal seal mask: query t sees key j quantized iff t > seal[j].
Exact (no approximation) simulation of a KIVI-like streaming cache in one teacher-forced pass; fp32 softmax."""
import torch


def group_q(q, n_kv):
    """[..., H, T, d] -> [..., Hkv, g, T, d] (HF repeat_kv convention: query head h -> kv head h // g)."""
    H = q.shape[-3]
    return q.reshape(*q.shape[:-3], n_kv, H // n_kv, *q.shape[-2:])


def mixed_attention(q, kf, vf, kq=None, vq=None, q_pos=None, k_pos=None, seal=None, scale=None, chunk=256,
                    want_entropy=False, want_probs=False):
    """q [..., Hkv, g, Tq, d]; kf/vf (and kq/vq) [..., Hkv, S, d]. Keys at positions k_pos (default 0..S-1),
    queries at q_pos (default last Tq positions). Key j visible to query t iff k_pos[j] <= t. If seal is given,
    key j uses kq/vq for queries with t > seal[j] (kq None -> original keys; vq None -> original values).
    Returns out [..., Hkv, g, Tq, dv] (fp32) and optionally per-query attention entropy / probabilities."""
    S, Tq = kf.shape[-2], q.shape[-2]
    dev = q.device
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if k_pos is None:
        k_pos = torch.arange(S, device=dev)
    if q_pos is None:
        q_pos = torch.arange(S - Tq, S, device=dev)
    f32 = lambda x: None if x is None else (x if x.dtype == torch.float64 else x.float())
    kf, vf, kq, vq = f32(kf), f32(vf), f32(kq), f32(vq)
    kfT = kf.unsqueeze(-3).transpose(-1, -2)
    kqT = kq.unsqueeze(-3).transpose(-1, -2) if kq is not None else None
    vf_ = vf.unsqueeze(-3)
    vq_ = vq.unsqueeze(-3) if vq is not None else None
    outs, ents, probs = [], [], []
    for c0 in range(0, Tq, chunk):
        qc = f32(q[..., c0:c0 + chunk, :])
        qp = q_pos[c0:c0 + chunk]
        vis = k_pos[None, :] <= qp[:, None]
        s = torch.matmul(qc, kfT) * scale
        M = None
        if seal is not None and (kq is not None or vq is not None):
            M = (qp[:, None] > seal[None, :]) & vis
            if kq is not None:
                s = torch.where(M, torch.matmul(qc, kqT) * scale, s)
        s = s.masked_fill(~vis, float("-inf"))
        p = torch.softmax(s, dim=-1)
        if M is not None and vq is not None:
            Mf = M.to(p.dtype)
            o = torch.matmul(p * (1 - Mf), vf_) + torch.matmul(p * Mf, vq_)
        else:
            o = torch.matmul(p, vf_)
        outs.append(o)
        if want_entropy:
            ents.append(-(p * torch.log(p.clamp_min(1e-30))).sum(-1))
        if want_probs:
            probs.append(p)
    out = torch.cat(outs, -2)
    extra = {}
    if want_entropy:
        extra["entropy"] = torch.cat(ents, -1)
    if want_probs:
        extra["probs"] = torch.cat(probs, -2)
    return (out, extra) if (want_entropy or want_probs) else out


def softmax_rows(z):
    z = z - z.max(-1, keepdim=True).values
    p = torch.exp(z)
    return p / p.sum(-1, keepdim=True)
