"""Node runners (one model load per shard; all arms of the shard run on it). Each returns `timings`."""
import os
import time
import numpy as np
import torch

from . import mathcore, quant, scoring, metrics, pipeline, worlds, common
from .common import lmio, Timer, append_jsonl, write_json, env_lock, sha16
from .solver import Lam, run_solver

# ------------------------------------------------------------------------------------------------ arm registry
# edges: true|shuffled|random|dense ; diff: delta|diag ; nuis0: nuisance/paraphrase target 0 instead of teacher Dt
ARM_DEFAULT = dict(solver="code", lamA=0.25, lamD=0.0, lamM=0.0, edges="true", diff="delta", nuis0=False, init="gptq",
                   edge_types=None, primary=False)
# PREREG v1.3 (E05-v2, the single pivot): objective "v13" = unscaled mean delta^2 on DNR-primary relevant edges.
V13 = {"diff": "sq", "edge_types": ["relevant"], "primary": True}
V13_DIFF = {"delta": "sq", "diag": "sqdiag"}


def arm_spec(a, sel_lambda, sel_solver=None, sel_objective=None):
    d = dict(ARM_DEFAULT)
    if sel_objective == "v13" and a.get("lamD") == "sel":  # downstream arms inherit the E05-v2 objective
        d["diff"] = V13_DIFF.get(a.get("diff", "delta"), a.get("diff"))
        if a.get("edges", "true") != "dense" and "edge_types" not in a:
            d.update(edge_types=["relevant"], primary=True)
    d.update(a)
    if sel_objective == "v13" and a.get("lamD") == "sel" and "diff" in a:
        d["diff"] = V13_DIFF.get(a["diff"], a["diff"])
    if d["solver"] == "sel":
        if sel_solver is None:
            lmio.fail("missing selection E07.solver")
        d["solver"] = sel_solver
    if d["lamD"] == "sel":
        if sel_lambda is None:
            lmio.fail("missing selection E05.lambda_D")
        d["lamD"] = float(sel_lambda)
    return d


# ------------------------------------------------------------------------------------------------------- E01
def run_e01(cfg, out):
    t = Timer()
    with t("checks"):
        r = mathcore.run_all()
    write_json(os.path.join(out, "e01_checks.json"), {"checks": r["checks"], "all_pass": r["all_pass"], "n_checks": r["n_checks"],
                                                      "note": r["note"]})
    write_json(os.path.join(out, "toy_results.json"), r["toy_results"])
    write_json(os.path.join(out, "toy_lattice_bits.json"), r["toy_lattice_bits"])
    print(f"E01 all_pass={r['all_pass']} n={r['n_checks']}", flush=True)
    return t.t


# ------------------------------------------------------------------------------------------------------- E02
def run_e02(cfg, out):
    t = Timer()
    S = pipeline.sizes(cfg)
    cfg = dict(cfg)
    if not cfg.get("smoke"):
        cfg.setdefault("sizes", {}).update(fit=64, dev=64, mech=0, text_fit=32, text_dev=8)
    splits = ("fit", "dev")
    c = pipeline.prepare(cfg, out, t, splits=splits)
    S = c.S
    smoke = {"model": c.prov, "split_check": c.split_check, "pairs": {s: len(c.P[s].edges) for s in splits}}
    # tokenization
    n_nodes = sum(len(c.P[s].nodes) + c.P[s].n_dropped_worlds * 4 for s in splits)
    n_bad = sum(c.P[s].n_invalid_nodes for s in splits)
    smoke["label_valid_frac"] = 1 - n_bad / max(n_nodes, 1)
    smoke["label_ids"] = list(c.lab)
    # determinism: rescore teacher
    with t("determinism"):
        sc2 = scoring.score_nodes(c.model, c.P["dev"].enc, c.lab, c.pad, c.device, S["score_tokens"])
    smoke["teacher_rescore_max_abs_diff"] = float((sc2["m"] - c.P["dev"].mt).abs().max())
    # edge sign: relevant edges teacher D sign vs label-implied direction
    df_t = metrics.edges_frame(c.P["dev"].edges, c.P["dev"].index, c.P["dev"].mt.numpy(), c.P["dev"].mt.numpy())
    rel = df_t[df_t.edit_type == "relevant"]
    exp_sign = np.where(rel.label_plus == "A", 1, -1) - np.where(rel.label_minus == "A", 1, -1)
    smoke["edge_sign_agreement_relevant"] = float(np.mean(np.sign(rel.Dt) == np.sign(exp_sign)))
    smoke["teacher_summary_dev"] = metrics.summarize(df_t)
    fp = quant.save_fp_state(c.model)
    lam = Lam(D=0.3)
    grad, acc, tg, ta = pipeline.fit_pools(c)
    smoke["cells"] = {}
    for method in ("bf16", "rtn", "gptq"):
        cell = {}
        with t(f"quant_{method}"):
            qm = None if method == "bf16" else quant.quantize(method, c.model, c.text_fit, 3, S["gs"], bs=S["calib_bs"],
                                                               progress=pipeline.progress_fn(f"quant_{method}"))
        if qm is not None:
            cell["legal"] = qm.legal()
            with t(f"pack_{method}"):
                ok, nb = qm.pack_roundtrip()
            cell["pack_roundtrip_ok"], cell["packed_bytes"] = ok, nb
            cell["bytes"] = qm.byte_report()
            cell["codes_sha"] = qm.codes_sha()
            # dequant-from-unpacked logits vs fake-quant logits
            m_fake = scoring.score_nodes(c.model, c.P["dev"].enc, c.lab, c.pad, c.device, S["score_tokens"])["m"]
            from . import pack as pk
            for n, qt in qm.t.items():
                d = pk.pack_tensor(qt.q.cpu().numpy(), qt.s.cpu().numpy(), qt.z.cpu().numpy().astype(np.uint8), qt.bits)
                q2, s2, z2 = pk.unpack_tensor(d)
                W = quant.dequant(torch.from_numpy(q2.astype(np.uint8)).to(qt.q.device), torch.from_numpy(s2.astype(np.float32)).to(qt.q.device),
                                  torch.from_numpy(z2.astype(np.float32)).to(qt.q.device), qt.gs, qm.dtype)
                quant.get_mod(c.model, n).weight.data.copy_(W)
            m_unp = scoring.score_nodes(c.model, c.P["dev"].enc, c.lab, c.pad, c.device, S["score_tokens"])["m"]
            cell["dequant_logit_margin_max_abs_diff"] = float((m_unp - m_fake).abs().max())
            qm.refresh_all()
        obj = pipeline.make_objective(c, c.P["fit"], lam, c.text_fit, c.tc_fit)
        mbs = pipeline.build_mbs(c, c.P["fit"], "true", grad[:2 * S["mb_worlds"]], tg)
        with torch.no_grad():
            comps = [obj(mb)[1] for mb in mbs]
        cell["loss_terms"] = {k: float(np.mean([float(x[k]) for x in comps])) for k in comps[0]}
        cell["finite_losses"] = bool(all(np.isfinite(v) for v in cell["loss_terms"].values()))
        rec = pipeline.eval_arm(c, f"{method}_w3" if qm else "bf16", splits=("dev",))
        cell["dev"] = {k: rec["dev"][k] for k in ("DNR_primary", "pair_sign_retention", "margin_rmse", "eligibility_rel", "n_primary")}
        cell["text_dev"] = rec["text_dev"]
        if method == "gptq":  # solver smoke + profiling on the real model (1 block, 1 proposal; 2 scale steps)
            snap = qm.snapshot()
            amb = pipeline.build_mbs(c, c.P["fit"], "true", acc, ta)
            gmb = pipeline.build_mbs(c, c.P["fit"], "true", grad, tg)
            prof = {}
            for kind in ("code", "scale"):
                qm.restore(snap)
                t0 = time.time()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                scfg = dict(G=S["G"], P=1, passes=1, K=S["K"], time_cap_h=0.25)
                from .solver import ScaleSolver
                sv = ScaleSolver(qm, obj, gmb, amb, amb[:1], scfg, lambda r: append_jsonl(os.path.join(out, f"solver_smoke_{kind}.jsonl"), r))
                if kind == "code":
                    a, _ = sv.run_block(0, 1, scfg["K"], 0, time.time() + 900)
                    prof[kind] = {"accepted": a}
                else:
                    prof[kind] = sv.run_scales(2, 900)
                prof[kind].update(seconds=round(time.time() - t0, 2), grad_evals=sv.n_grad_evals, fwd=sv.n_fwd,
                                  legal=qm.legal(), peak_vram_gb=lmio.peak_vram_gb())
            cell["solver_smoke"] = prof
            qm.restore(snap)
        smoke["cells"][method] = cell
        quant.restore_fp_state(c.model, fp)
        append_jsonl(os.path.join(out, "e02_progress.jsonl"), {"method": method, "done": True})
    smoke["checks"] = {
        "finite_losses": all(v["finite_losses"] for v in smoke["cells"].values()),
        "codes_roundtrip": all(v.get("pack_roundtrip_ok", True) and v.get("legal", True) for v in smoke["cells"].values()),
        "dequant_logit_max_abs_diff": max(v.get("dequant_logit_margin_max_abs_diff", 0.0) for v in smoke["cells"].values()),
        "unique_split_ids": bool(c.split_check["ok"]),
        "label_valid_frac": smoke["label_valid_frac"],
        "teacher_rescore_max_abs_diff": smoke["teacher_rescore_max_abs_diff"],
    }
    # v1.2: teacher eligibility screen on FIT+DEV only (never mech/test) for the Wave-1 screen models, so a generator
    # the teacher cannot solve is caught here instead of after the E03 GPU runs.
    smoke["teacher_screen"] = {}
    scr = cfg.get("screen_models") or []
    if scr:
        g = worlds.build_graph(c.seed, {"fit": int(cfg.get("screen_pairs", 480)), "dev": int(cfg.get("screen_pairs", 480))})
        del c.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        for repo in scr:
            with t(f"screen_{repo}"):
                if cfg.get("smoke"):
                    mdl, tk = common.tiny_model("qwen", len(c.tok)), c.tok
                else:
                    if lmio.find_model(repo) is None:
                        smoke["teacher_screen"][repo] = {"status": "missing_asset"}
                        continue
                    mdl, tk, _ = lmio.load_model(repo, dtype="bfloat16", device=c.device, attn="sdpa")
                    if tk.pad_token_id is None:
                        tk.pad_token = tk.eos_token
                res = {}
                for sp in ("fit", "dev"):
                    P = pipeline.PairSet(sp, g[sp], tk, 1024)
                    sc = scoring.score_nodes(mdl, P.enc, scoring.label_ids(tk), tk.pad_token_id, c.device, S["score_tokens"])
                    df = metrics.edges_frame(P.edges, P.index, sc["m"].numpy(), sc["m"].numpy())
                    sm = metrics.summarize(df)
                    res[sp] = {"eligibility_rel": sm["eligibility_rel"],
                               "per_family": {f: v["eligibility"] for f, v in sm["per_family"].items()}}
                smoke["teacher_screen"][repo] = res
                del mdl
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    write_json(os.path.join(out, "smoke.json"), smoke)
    with open(os.path.join(out, "environment.lock"), "w") as f:
        f.write("\n".join(env_lock()) + "\n")
    write_json(os.path.join(out, "export_checks.json"), {m: {k: v for k, v in cell.items() if k in
                                                             ("legal", "pack_roundtrip_ok", "packed_bytes", "bytes", "codes_sha",
                                                              "dequant_logit_margin_max_abs_diff")} for m, cell in smoke["cells"].items()})
    return t.t


# ------------------------------------------------------------------------------------------------------- E03
def run_e03(cfg, out):
    t = Timer()
    c = pipeline.prepare(cfg, out, t, splits=("dev", "mech"), topk_splits=())
    S = c.S
    teach = {}
    for s in ("dev", "mech"):
        P = c.P[s]
        df = metrics.edges_frame(P.edges, P.index, P.mt.numpy(), P.mt.numpy())
        teach[s] = {k: v for k, v in metrics.summarize(df).items() if k in ("eligibility_rel", "n_primary", "n_relevant",
                                                                           "teacher_correct_pair_rate_relevant", "per_family")}
    write_json(os.path.join(out, "teacher.json"), teach)
    fp = quant.save_fp_state(c.model)
    n_cells = len(cfg["methods"]) * len(cfg["bits"])
    k = 0
    for b in cfg["bits"]:
        for method in cfg["methods"]:
            tag = f"{method}_w{b}"
            with t(f"quant_{tag}"):
                qm = quant.quantize(method, c.model, c.text_fit, b, S["gs"], bs=S["calib_bs"], progress=pipeline.progress_fn(f"quant_{tag}"))
            with t(f"eval_{tag}"):
                rec = pipeline.eval_arm(c, tag)
            ok, nb = qm.pack_roundtrip(list(qm.t)[:7])
            rec_b = {"cell": tag, "method": qm.method, "bits": b, "quant_s": qm.quant_s, "bytes": qm.byte_report(),
                     "pack_roundtrip_ok_block0": ok, "legal": qm.legal(), "codes_sha": qm.codes_sha()}
            # matched-RMS random perturbation null (per row-group RMS of this cell's weight error; NOT a quantizer)
            if cfg.get("null", True) and method != "awq":  # AWQ folds scales into norms: weight-space null not comparable
                gen = torch.Generator(device="cpu").manual_seed(int(cfg.get("seed", 17)) * 1000 + b)
                with torch.no_grad():
                    for n, qt in qm.t.items():
                        mod = quant.get_mod(c.model, n)
                        Wq = mod.weight.data.float()
                        Wf = fp[f"{n}.weight"].float()
                        o, i_ = Wq.shape
                        rms = (Wq - Wf).view(o, i_ // qt.gs, qt.gs).pow(2).mean(-1).sqrt()
                        noise = torch.randn(o, i_, generator=gen).to(Wq.device).view(o, i_ // qt.gs, qt.gs) * rms[..., None]
                        mod.weight.data.copy_((Wf + noise.view(o, i_)).to(mod.weight.dtype))
                with t(f"eval_{tag}_null"):
                    pipeline.eval_arm(c, f"{tag}_null")
            append_jsonl(os.path.join(out, "quant_cells.jsonl"), rec_b)
            quant.restore_fp_state(c.model, fp)
            k += 1
            lmio.progress("e03_cells", k, n_cells)
    return t.t


# ------------------------------------------------------------------------------------------------ E05/E06/E07
def run_solver_node(cfg, out):
    t = Timer()
    arms = [arm_spec(a, cfg.get("lambda_D"), cfg.get("solver"), cfg.get("objective")) for a in cfg["arms"]]
    need_rand = any(a["edges"] == "random" for a in arms)
    c = pipeline.prepare(cfg, out, t, splits=("fit", "dev", "mech"), random_edit_nodes=need_rand)
    S = dict(c.S)
    S.update({k: cfg[k] for k in ("G", "P", "passes", "K", "time_cap_h") if k in cfg})
    bits = int(cfg.get("bits", 3))
    P = c.P["fit"]
    grad, acc, tg, ta = pipeline.fit_pools(c)
    inits = {}
    ext = None
    if cfg.get("external_eval"):
        from . import tasks
        with t("external_load"):
            ext = tasks.load(c)  # tokenized once per shard; shared by all arms

    def get_init(kind):
        if kind in inits:
            return inits[kind]
        fp = quant.save_fp_state(c.model)
        if kind == "gptq":
            calib, kw = c.text_fit, {}
        elif kind == "gptq_pairs":  # pair endpoints as plain calibration (+ the same text)
            calib = quant.as_batches(c.text_fit, S["calib_bs"]) + node_batches(c, P, grad, "calib")
            kw = {}
        elif kind == "fairgptq":  # H + a * dX dX^T from the same fit pairs (answer-position differences)
            calib = quant.as_batches(c.text_fit, S["calib_bs"]) + node_batches(c, P, grad, "pairdiff")
            kw = {"pair_alpha": float(cfg.get("pair_alpha", 1.0))}
        else:
            raise ValueError(kind)
        with t(f"init_{kind}"):
            qm = quant.quantize("gptq", c.model, calib, bits, S["gs"], bs=S["calib_bs"], progress=pipeline.progress_fn(f"init_{kind}"), **kw)
        snap = qm.snapshot()
        inits[kind] = (qm, snap)
        quant.restore_fp_state(c.model, fp)
        return inits[kind]

    for ai, a in enumerate(arms):
        name = a.get("name", f"arm{ai}")
        qm, snap = get_init(a["init"])
        qm.restore(snap)
        init_sha = qm.codes_sha()
        lam = Lam(A=a["lamA"], D=a["lamD"], M=a["lamM"])
        info = {"init_codes_sha": init_sha}
        if a["solver"] != "none":
            gm = pipeline.build_mbs(c, P, a["edges"], grad, tg, nuis_zero=a["nuis0"], edge_types=a["edge_types"], primary=a["primary"])
            am = pipeline.build_mbs(c, P, a["edges"], acc, ta, nuis_zero=a["nuis0"], edge_types=a["edge_types"], primary=a["primary"])
            obj = pipeline.make_objective(c, P, lam, c.text_fit, c.tc_fit, a["diff"])
            trace = os.path.join(out, f"trace_{name}.jsonl")

            def log(r, _tr=trace):
                append_jsonl(_tr, r)
                if r.get("event") == "monitor":
                    lmio.progress(f"solver_{name}", r["layer"] + 1, len(c.model.model.layers))
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            with t(f"solve_{name}"):
                info.update(run_solver(a["solver"], qm, obj, gm, am, am[:2], S, log))
            info["peak_vram_gb"] = lmio.peak_vram_gb()
        with t(f"pack_{name}"):
            ok, nb = qm.pack_roundtrip()
        info.update(pack_roundtrip_ok=ok, packed_bytes=nb, legal=qm.legal(), final_codes_sha=qm.codes_sha(),
                    bytes=qm.byte_report())
        with t(f"eval_{name}"):
            rec = pipeline.eval_arm(c, name, dev_objective_lam=Lam(D=a["lamD"] if a["lamD"] else float(cfg.get("lambda_D") or 0.0)),
                                    diff_kind=a["diff"] if a["diff"] in ("sq", "delta") else ("sq" if cfg.get("objective") == "v13" else "delta"))
        rec_arm = {"arm": name, "spec": a, "info": info, "dev": rec.get("dev"), "mech": rec.get("mech"),
                   "text_dev": rec["text_dev"], "ppl_rel_increase": rec["ppl_rel_increase"], "dev_objective": rec.get("dev_objective"),
                   "dev_objective_terms": rec.get("dev_objective_terms")}
        if cfg.get("external_eval"):  # E09: WikiText-2 validation PPL + small dev tasks (never final test)
            from . import tasks
            with t(f"external_{name}"):
                rec_arm["external"] = tasks.evaluate(c, name, ext)
        append_jsonl(os.path.join(out, "arms.jsonl"), rec_arm)
        lmio.progress("arms", ai + 1, len(arms))
    return t.t


# ------------------------------------------------------------------------------------------------------- E04
def matched_rms_code_null(qm_ref, fp, bits, gs, seed):
    """In-format random null: RTN codes of the FP weights plus random legal +-1 code moves on a random fraction f of
    weights per tensor, f chosen so E[err^2] matches the reference (GPTQ) tensor's weight-error mean square
    (moving a weight by one step adds ~s^2 to its squared error). Achieved RMS ratio is reported."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    out, ratios = {}, []
    maxq = (1 << bits) - 1
    for n, qr in qm_ref.t.items():
        W = fp[f"{n}.weight"].float()
        Wr = quant.dequant(qr.q, qr.s, qr.z, gs, torch.float32)
        target = (Wr - W).pow(2).mean()
        rt = quant.rtn_tensor(W, bits, gs)
        se = rt.s.repeat_interleave(gs, 1)
        base = (quant.dequant(rt.q, rt.s, rt.z, gs, torch.float32) - W).pow(2).mean()
        f = float(((target - base) / se.pow(2).mean()).clamp(0, 1))
        u = torch.rand(W.shape, generator=gen).to(W.device)
        sgn = torch.where(torch.rand(W.shape, generator=gen).to(W.device) < .5, -1, 1)
        q = rt.q.to(torch.int16)
        sgn = torch.where(q + sgn > maxq, -1, torch.where(q + sgn < 0, 1, sgn))
        q = torch.where(u < f, q + sgn, q).clamp(0, maxq).to(torch.uint8)
        qt = quant.QTensor(q, rt.s, rt.z, bits, gs)
        ach = (quant.dequant(q, rt.s, rt.z, gs, torch.float32) - W).pow(2).mean()
        ratios.append(float((ach / target.clamp(min=1e-30)).sqrt()))
        out[n] = qt
    return out, ratios


def run_e04(cfg, out):
    import pandas as pd
    t = Timer()
    c = pipeline.prepare(cfg, out, t, splits=("dev", "mech"), topk_splits=())
    S = c.S
    b = int(cfg.get("bits", 3))
    fp = quant.save_fp_state(c.model)
    with t("quant_gptq"):
        qm = quant.quantize("gptq", c.model, c.text_fit, b, S["gs"], bs=S["calib_bs"], progress=pipeline.progress_fn("quant_gptq"))
    snap = qm.snapshot()
    probe = os.path.join(out, "block_probe.csv")
    rows = []

    def record(tag, extra):
        rec = pipeline.eval_arm(c, tag)
        for sp in ("dev", "mech"):
            d = rec[sp]
            rows.append(dict(intervention=tag, split=sp, DNR=d["DNR_primary"], R_cov=d["R_cov_primary"],
                             retention=d["pair_sign_retention"], dir_retention=d["contrast_dir_retention"],
                             margin_rmse=d["margin_rmse"], n_primary=d["n_primary"], text_kl=rec["text_dev"]["kl"], **extra))
        pd.DataFrame(rows).to_csv(probe, index=False)  # rewritten after every intervention (partial results survive)
        return rec

    record(f"gptq_w{b}", {"kind": "reference"})
    # pair-shuffled null on the GPTQ margins (pure re-pairing within family x edit_type; no new forward)
    for sp in ("dev", "mech"):
        df = pd.read_parquet(os.path.join(out, f"edges_gptq_w{b}_{sp}.parquet"))
        rng = np.random.default_rng(int(cfg.get("seed", 17)))
        sh = df.copy()
        for _, idx in sh.groupby(["family", "edit_type"]).groups.items():
            idx = np.array(list(idx))
            perm = rng.permutation(idx)
            sh.loc[idx, ["mt_plus", "mq_plus", "label_plus"]] = df.loc[perm, ["mt_plus", "mq_plus", "label_plus"]].values
        sh = metrics.add_derived(sh.drop(columns=[x for x in sh.columns if x not in
                                                  ("edge_id", "world_id", "family", "edit_type", "split", "template_id",
                                                   "label_minus", "label_plus", "mt_minus", "mt_plus", "mq_minus", "mq_plus")]))
        # eligibility is recomputed on the shuffled pairs (teacher-only), so the subset is placebo-consistent
        sm = metrics.summarize(sh)
        sh.to_parquet(os.path.join(out, f"edges_gptq_w{b}_pairshuf_{sp}.parquet"), index=False)
        rows.append(dict(intervention=f"gptq_w{b}_pairshuf", split=sp, DNR=sm["DNR_primary"], R_cov=sm["R_cov_primary"],
                         retention=sm["pair_sign_retention"], dir_retention=sm["contrast_dir_retention"],
                         margin_rmse=sm["margin_rmse"], n_primary=sm["n_primary"], kind="pair_shuffled_null"))
    # matched-RMS in-format random code nulls (2 draws)
    for r in range(int(cfg.get("n_null", 2))):
        nul, ratios = matched_rms_code_null(qm, fp, b, S["gs"], 1000 * int(cfg.get("seed", 17)) + r)
        for n, qt in nul.items():
            qm.set(n, qt)
        record(f"null{r}_w{b}", {"kind": "matched_rms_code_null", "rms_ratio_median": float(np.median(ratios)),
                                 "rms_ratio_min": float(np.min(ratios)), "rms_ratio_max": float(np.max(ratios))})
        qm.restore(snap)
    # block restoration: FP weights for the 7 linears of one block, all other blocks GPTQ
    L = len(c.model.model.layers)
    for li in sorted({0, L // 3, (2 * L) // 3, L - 1}):
        for n in quant.LINEARS:
            name = f"model.layers.{li}.{n}"
            quant.get_mod(c.model, name).weight.data.copy_(fp[f"{name}.weight"])
        record(f"restore_L{li}_w{b}", {"kind": "block_restoration", "layer": li})
        qm.restore(snap)
    write_json(os.path.join(out, "e04_summary.json"), {"legal": qm.legal(), "codes_sha": qm.codes_sha(), "n_rows": len(rows)})
    return t.t


def node_batches(c, P, worlds_, kind):
    """Padded batches of fit pair prompts. kind 'calib': all real tokens add to H. kind 'pairdiff': rows ordered
    (minus, plus) per true edge, field 'last' = answer position."""
    rows = []
    if kind == "calib":
        rows = [r for w in worlds_ for r in P.world_nodes[w]]
        pairs = None
    else:
        pairs = [(P.index[e["src"]], P.index[e["dst"]]) for w in worlds_ for e in P.world_edges[w]]
        rows = [r for p in pairs for r in p]
    out = []
    bs = 32
    for i in range(0, len(rows), bs):
        rr = rows[i:i + bs]
        ids, att, last = scoring.pad_batch([P.enc[r] for r in rr], c.pad, "cpu")
        out.append({"ids": ids, "att": att, "last": last, "kind": kind})
    return out


RUNNERS = {"E01": run_e01, "E02": run_e02, "E03_Q": run_e03, "E03_L": run_e03, "E04_Q": run_e04, "E04_L": run_e04}
for _n in ("E05", "E06", "E07", "E08_Q", "E08_L", "E09_Q", "E09_L", "E12_Q", "E12_L", "E14_Q", "E14_L", "E15_Q", "E15_L"):
    RUNNERS[_n] = run_solver_node
