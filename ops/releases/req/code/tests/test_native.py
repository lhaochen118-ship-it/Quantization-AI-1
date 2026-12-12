"""Native parity, fold parity and no-teacher dependency on tiny random OLMoE / Qwen2-MoE models."""
import pytest
import torch

from req import moe as M
from req import router as R


@pytest.fixture(params=["O", "Q"])
def ctx(request):
    m = M.tiny_model(request.param)
    return M.install(m)


def test_install_and_native_parity(ctx):
    assert ctx.info["n_moe"] == M.expected_moe_count(ctx.model.config) == 2
    ids = torch.randint(3, 500, (2, 24))
    with torch.no_grad():
        ctx.mode = "native"; a = ctx.model(input_ids=ids).logits
        ctx.mode = "teacher"; b = ctx.model(input_ids=ids).logits
    assert (a - b).abs().max() <= 1e-5 * a.abs().max()


def test_no_teacher_dependency(ctx):
    ids = torch.randint(3, 500, (2, 24))
    M.quantize_experts(ctx, ids, method="rtn", log=lambda *a: None)
    with torch.no_grad():
        ctx.mode = "student"; s1 = ctx.model(input_ids=ids).logits.clone()
        for L in ctx.layers:  # poison FP expert weights: student must not read them
            L.Wgu.data.fill_(float("nan")); L.Wd.data.fill_(float("nan"))
        s2 = ctx.model(input_ids=ids).logits
    assert torch.isfinite(s2).all() and torch.equal(s1, s2)


def test_fold_parity_and_exact_k(ctx):
    ids = torch.randint(3, 500, (2, 24))
    M.quantize_experts(ctx, ids, method="rtn", log=lambda *a: None)
    L = ctx.layers[0]
    caps, _ = M.run(ctx, ids, "student", bs=2, capture=[0])
    x = caps[0]["h"]
    dW = torch.randn(L.E, L.H) * 0.05
    Wf = R.fold(L.Wr, dW)
    _, _, ti_ref, _ = L.route(x, (L.Wr.float() + dW).to(L.Wr.dtype))
    ctx.router_w = {0: Wf}
    caps2, _ = M.run(ctx, ids, "student", bs=2, capture=[0])
    assert torch.equal(torch.sort(caps2[0]["topi"], -1).values, torch.sort(ti_ref, -1).values)
    assert caps2[0]["topi"].shape[-1] == L.k
    ctx.router_w = {}
