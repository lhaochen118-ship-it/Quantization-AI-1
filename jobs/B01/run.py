"""W1-05 B01 — Extract Native Kernel Arithmetic Contract (KCQ, gate B1).

Backend: bitsandbytes 0.51.0 NF4 (blocksize 64), CUDA. CPU-only job: the contract is extracted from the pinned
source (git tag 0.51.0) and statically checked against the SASS shipped in the 0.51.0 wheel; CUDA kernels are
NOT executed here (direct GPU tests are defined in gpu_contract_tests.py and are pending).

Usage: python3 jobs/B01/run.py [UTC_STAMP]
Env:   B01_SCRATCH (default /tmp/claude-0/s/451481194147/scratchpad/b01) holds the clone, wheel, tools, site dir.
"""
import glob, hashlib, json, os, re, shutil, subprocess, sys, time, zipfile
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "jobs", "B00"))
import jsonschema  # noqa: E402
import torch  # noqa: E402
from qv02.evidence import run_dir, write_manifest, write_gate, sha256_file  # noqa: E402
import contract_schema as B00S  # noqa: E402
import contract_spec as CS  # noqa: E402
import bnb_nf4_reference as R  # noqa: E402

SCR = os.environ.get("B01_SCRATCH", "/tmp/claude-0/s/451481194147/scratchpad/b01")
CLONE = os.path.join(SCR, "bnb_src")
WHL_DIR = os.path.join(SCR, "whl")
WHEEL = os.path.join(WHL_DIR, "bitsandbytes-0.51.0-py3-none-manylinux_2_24_x86_64.whl")
SITE = os.path.join(SCR, "site")
TOOLS = os.path.join(SCR, "tools")
CUOBJDUMP = os.path.join(TOOLS, "cuobj", "nvidia", "cu13", "bin", "cuobjdump")
NVDISASM_DIR = os.path.join(TOOLS, "nvdis", "nvidia", "cu13", "bin")
SRC = ["bnb_nf4_reference.py", "contract_spec.py", "gpu_contract_tests.py", "test_b01.py", "run.py"]
B00_RUN = os.path.join(ROOT, "runs", "B00", "20261212T144608Z")
LOG = []


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ============================================================ inputs: pinned clone, wheel, tools
def ensure_inputs():
    info = {}
    if not os.path.isdir(os.path.join(CLONE, ".git")):
        os.makedirs(SCR, exist_ok=True)
        r = sh(["git", "clone", "--depth", "1", "--branch", CS.PINNED_TAG,
                "https://github.com/bitsandbytes-foundation/bitsandbytes", CLONE])
        log("clone rc", r.returncode, r.stderr[-300:])
    head = sh(["git", "-C", CLONE, "rev-parse", "HEAD"]).stdout.strip()
    tag_commit = sh(["git", "-C", CLONE, "rev-parse", f"{CS.PINNED_TAG}^{{commit}}"]).stdout.strip()
    dirty = sh(["git", "-C", CLONE, "status", "--porcelain"]).stdout.strip()
    info["clone"] = {"path": CLONE, "head": head, "tag": CS.PINNED_TAG, "tag_commit": tag_commit,
                     "matches_pinned": head == CS.PINNED_COMMIT == tag_commit, "worktree_clean": dirty == "",
                     "commit_date": sh(["git", "-C", CLONE, "log", "-1", "--format=%cI %s"]).stdout.strip()}
    if not os.path.isfile(WHEEL):
        os.makedirs(WHL_DIR, exist_ok=True)
        r = sh([sys.executable, "-m", "pip", "download", "bitsandbytes==0.51.0", "--no-deps", "-d", WHL_DIR])
        log("pip download rc", r.returncode)
    info["wheel"] = {"file": os.path.basename(WHEEL), "sha256": sha256_file(WHEEL), "bytes": os.path.getsize(WHEEL)}
    ex = os.path.join(WHL_DIR, "ex")
    if not os.path.isdir(os.path.join(ex, "bitsandbytes")):
        with zipfile.ZipFile(WHEEL) as z:
            z.extractall(ex)
    libs = sorted(glob.glob(os.path.join(ex, "bitsandbytes", "libbitsandbytes_*.so")))
    rec = {}
    with zipfile.ZipFile(WHEEL) as z:
        for line in z.read("bitsandbytes-0.51.0.dist-info/RECORD").decode().splitlines():
            parts = line.split(",")
            if len(parts) == 3 and parts[0].endswith(".so"):
                rec[os.path.basename(parts[0])] = parts[1]
    info["wheel"]["libs"] = {os.path.basename(p): {"sha256": sha256_file(p), "bytes": os.path.getsize(p),
                                                   "record_hash": rec.get(os.path.basename(p))} for p in libs}
    if not os.path.isdir(os.path.join(SITE, "bitsandbytes")):
        r = sh([sys.executable, "-m", "pip", "install", "--no-deps", "--target", SITE, WHEEL])
        log("pip install --target rc", r.returncode)
    for pkg, d in (("nvidia-cuda-cuobjdump", "cuobj"), ("nvidia-cuda-nvdisasm", "nvdis")):
        if not os.path.isdir(os.path.join(TOOLS, d, "nvidia")):
            os.makedirs(os.path.join(TOOLS, d), exist_ok=True)
            r = sh([sys.executable, "-m", "pip", "download", "--no-deps", "-d", TOOLS, pkg])
            w = sorted(glob.glob(os.path.join(TOOLS, pkg.replace("-", "_") + "-*.whl")))
            if w:
                with zipfile.ZipFile(w[-1]) as z:
                    z.extractall(os.path.join(TOOLS, d))
    for exe in (CUOBJDUMP, os.path.join(NVDISASM_DIR, "nvdisasm")):
        if os.path.isfile(exe):
            os.chmod(exe, 0o755)
    info["tools"] = {"cuobjdump": sh([CUOBJDUMP, "--version"]).stdout.strip().splitlines()[-1] if os.path.isfile(CUOBJDUMP) else None,
                     "nvdisasm": sh([os.path.join(NVDISASM_DIR, "nvdisasm"), "--version"]).stdout.strip().splitlines()[-1]
                     if os.path.isfile(os.path.join(NVDISASM_DIR, "nvdisasm")) else None}
    return info, libs


# ============================================================ citations
def resolve_cites():
    out, bad = {}, []
    for cid, (path, start, end, after) in CS.CITES.items():
        fp = os.path.join(CLONE, path)
        if not os.path.isfile(fp):
            bad.append((cid, "missing file"))
            continue
        L = open(fp, encoding="utf-8").read().split("\n")
        i0 = 0
        if after:
            a = [i for i, l in enumerate(L) if after in l]
            if not a:
                bad.append((cid, "missing anchor"))
                continue
            i0 = a[0]
        s = [i for i in range(i0, len(L)) if start in L[i]]
        if not s:
            bad.append((cid, "missing start"))
            continue
        s0 = s[0]
        e0 = s0
        if end:
            e = [i for i in range(s0, len(L)) if end in L[i]]
            if not e:
                bad.append((cid, "missing end"))
                continue
            e0 = e[0]
        snippet = "\n".join(L[s0:e0 + 1])
        url = f"{CS.REPO}/blob/{CS.PINNED_COMMIT}/{path}#L{s0 + 1}" + (f"-L{e0 + 1}" if e0 > s0 else "")
        out[cid] = {"path": path, "line_start": s0 + 1, "line_end": e0 + 1, "url": url,
                    "snippet_sha256": hashlib.sha256(snippet.encode()).hexdigest(), "first_line": L[s0].strip()[:160],
                    "start_needle_occurrences_in_file": sum(start in l for l in L)}
    return out, bad


# ============================================================ SASS (static, shipped binary)
def _sass(lib, arch, fn):
    env = dict(os.environ, PATH=NVDISASM_DIR + os.pathsep + os.environ.get("PATH", ""))
    r = sh([CUOBJDUMP, "-sass", "-arch", arch, "-fun", fn, lib], env=env)
    return r.stdout


INSN = re.compile(r"^\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[0-9T] )?\s*([A-Z0-9_.]+)(.*?);", re.M)


def _hist(text):
    h = {}
    for m in INSN.finditer(text):
        h[m.group(1)] = h.get(m.group(1), 0) + 1
    return h


def _lines(text, opprefix):
    return [m.group(1) + m.group(2) for m in INSN.finditer(text) if m.group(1).startswith(opprefix)]


FN = {
    "q4_half": "_Z23kQuantizeBlockwiseSmallI6__halfLi64ELi2EEvPfPT_S1_PhS1_il",
    "q4_bf16": "_Z23kQuantizeBlockwiseSmallI13__nv_bfloat16Li64ELi2EEvPfPT_S1_PhS1_il",
    "q4_f32": "_Z23kQuantizeBlockwiseSmallIfLi64ELi2EEvPfPT_S0_PhS0_il",
    "q8_f32_256": "_Z18kQuantizeBlockwiseIfLi256ELi2ELi0ELi0EEvPfPT_S0_PhS0_il",
    "dq4_half": "_Z20kDequantizeBlockwiseI6__halfLi512ELi64ELi8ELi2EEvPfPhS1_PT_il",
    "dq4_bf16": "_Z20kDequantizeBlockwiseI13__nv_bfloat16Li512ELi64ELi8ELi2EEvPfPhS1_PT_il",
    "dq4_f32": "_Z20kDequantizeBlockwiseIfLi512ELi64ELi8ELi2EEvPfPhS0_PT_il",
    "dq8_f32": "_Z20kDequantizeBlockwiseIfLi512ELi64ELi8ELi0EEvPfPhS0_PT_il",
}
for _m in (1, 2, 3):
    FN[f"simt_half_M{_m}"] = f"_Z14gemm_4bit_simtI6__halfLi{_m}EEvPKT_PKhPKfS5_S7_S7_PS1_S3_iiiii"
    FN[f"simt_bf16_M{_m}"] = f"_Z14gemm_4bit_simtI13__nv_bfloat16Li{_m}EEvPKT_PKhPKfS5_S7_S7_PS1_S3_iiiii"


def sass_checks(libs, d):
    """Static checks of the shipped SASS for sm_75 and sm_120 in every CUDA lib of the wheel."""
    os.makedirs(os.path.join(d, "sass"), exist_ok=True)
    thr_bits = sorted(int(b) & 0xFFFFFFFF for b in R.bits32(R.NF4_THRESHOLDS).tolist())
    res = {"per_lib": {}, "checks": {}}
    arch_list = {}
    comp = {}
    for lib in libs:
        name = os.path.basename(lib)
        if "cuda" not in name:
            continue
        el = sh([CUOBJDUMP, "--list-elf", lib]).stdout
        arch_list[name] = sorted(set(re.findall(r"\.(sm_\d+)\.", el)))
        b = open(lib, "rb").read()
        comp[name] = {"nvcc": sorted(set(x.decode("latin1") for x in re.findall(rb"Cuda compilation tools[^\x00]{0,60}", b))),
                      "gcc": sorted(set(x.decode("latin1") for x in re.findall(rb"GCC: \([^\x00]{0,50}", b)))}
        for arch in ("sm_75", "sm_120"):
            if arch not in arch_list[name]:
                continue
            per = {}
            for key, fn in FN.items():
                t = _sass(lib, arch, fn)
                if not t.strip() or "Function" not in t:
                    per[key] = {"present": False}
                    continue
                h = _hist(t)
                e = {"present": True, "hist": h}
                if key.startswith("q4_") or key == "q8_f32_256":
                    imms = set()
                    for ln in _lines(t, "FSETP.GT"):
                        m = re.search(r",\s*(-?[0-9.]+(?:e[-+]?\d+)?)\s*,\s*!?P?T?", ln)
                        if m:
                            imms.add(int(R.bits32(torch.tensor(R.fp32_from_decimal(m.group(1)))).item()) & 0xFFFFFFFF)
                    e["fsetp_gt_imm_bits"] = sorted(imms)
                if key.startswith("simt_"):
                    e["hfma2_lines"] = _lines(t, "HFMA2")
                per[key] = e
                if lib.endswith("cuda130.so"):
                    open(os.path.join(d, "sass", f"{name}.{arch}.{key}.sass"), "w").write(t)
            res["per_lib"][f"{name}:{arch}"] = per

    def all_present(keys):
        return all(per.get(k, {}).get("present") for per in res["per_lib"].values() for k in keys)

    def over(keys, pred):
        bad = []
        for lk, per in res["per_lib"].items():
            for k in keys:
                e = per.get(k, {})
                if not e.get("present") or not pred(e, lk):
                    bad.append(f"{lk}:{k}")
        return bad

    q4 = ["q4_half", "q4_bf16", "q4_f32"]
    nonftz = lambda h, op: sum(v for k, v in h.items() if k.startswith(op) and ".FTZ" not in k)  # noqa: E731
    chk = res["checks"]
    chk["SASS_ARCH_LIST"] = {"desc": "cuobjdump --list-elf per CUDA lib; sm_75 cubin in every lib; sm_120 in cuda128+",
                             "arch_list": arch_list,
                             "passed": bool(arch_list) and all("sm_75" in v for v in arch_list.values()) and all(
                                 "sm_120" in v for k, v in arch_list.items() if re.search(r"cuda1(2[89]|3\d)", k))}
    chk["SASS_COMPILER_STRINGS"] = {"desc": "embedded nvcc/gcc identification strings (sections may be compressed)",
                                    "strings": comp, "passed": all(c["gcc"] for c in comp.values())}
    b = over(q4, lambda e, lk: e["hist"].get("MUFU.RCP", 0) >= 1 and not any(k.startswith("FCHK") or k.startswith("CALL") for k in e["hist"]))
    chk["SASS_Q4_RCP"] = {"desc": "NF4 quantize kernels: reciprocal is a single MUFU.RCP (approximate); no FCHK / "
                                  "division slow-path call", "violations": b, "passed": not b and all_present(q4)}
    b = over(q4, lambda e, lk: nonftz(e["hist"], "FMUL") == 0 and nonftz(e["hist"], "FMNMX") == 0 and nonftz(e["hist"], "FSETP") == 0
             and e["hist"].get("FMUL.FTZ", 0) >= 1 and e["hist"].get("FMNMX.FTZ", 0) >= 1)
    chk["SASS_Q4_FTZ"] = {"desc": "NF4 quantize kernels: every FMUL/FMNMX/FSETP carries .FTZ", "violations": b,
                          "passed": not b and all_present(q4)}
    b = over(q4, lambda e, lk: e["fsetp_gt_imm_bits"] == thr_bits)
    chk["SASS_Q4_THRESH"] = {"desc": "NF4 quantize kernels: the set of FSETP.GT immediates equals the 15 fp32 thresholds of "
                                     "the reference (correct decimal->fp32 rounding of the source literals)",
                             "expected_bits": [f"{x:08x}" for x in thr_bits], "violations": b,
                             "passed": not b and all_present(q4)}
    b = over(["q8_f32_256"], lambda e, lk: e["hist"].get("MUFU.RCP", 0) >= 1 and e["hist"].get("FADD.FTZ", 0) >= 1
             and nonftz(e["hist"], "FMUL") == 0 and nonftz(e["hist"], "FADD") == 0)
    chk["SASS_Q8"] = {"desc": "8-bit blockwise quantize (nested absmax, bs256): MUFU.RCP reciprocal, midpoints with "
                              "FADD.FTZ/FMUL.FTZ", "violations": b, "passed": not b and all_present(["q8_f32_256"])}
    rn_cvt = lambda h, pref: any(k.startswith(pref) for k in h) and not any(  # noqa: E731
        k.startswith("F2F") and any(x in k for x in (".RZ", ".RM", ".RP", ".TRUNC", ".FLOOR", ".CEIL")) for k in h)
    b = over(["dq4_half"], lambda e, lk: nonftz(e["hist"], "FMUL") == 0 and e["hist"].get("FMUL.FTZ", 0) >= 1
             and (rn_cvt(e["hist"], "F2FP.F16.F32") or rn_cvt(e["hist"], "F2F.F16.F32")))
    b += over(["dq4_bf16"], lambda e, lk: nonftz(e["hist"], "FMUL") == 0 and e["hist"].get("FMUL.FTZ", 0) >= 1
              and (rn_cvt(e["hist"], "F2FP.BF16") or lk.endswith("sm_75")))
    b += over(["dq4_f32", "dq8_f32"], lambda e, lk: nonftz(e["hist"], "FMUL") == 0 and e["hist"].get("FMUL.FTZ", 0) >= 1)
    chk["SASS_DQ4"] = {"desc": "dequantize kernels: value = FMUL.FTZ(lut, absmax) then a default-rounding (RN) F2F/F2FP "
                               "conversion (sm_75 bf16: integer-emulated RN, no F2FP)", "violations": b,
                       "passed": not b and all_present(["dq4_half", "dq4_bf16", "dq4_f32", "dq8_f32"])}
    simt_h = [f"simt_half_M{m}" for m in (1, 2, 3)]
    hfma_ok = lambda lines: all(re.search(r",\s*-RZ\s*$", l.strip()) or re.search(r"-RZ,\s*RZ,", l) for l in lines)  # noqa: E731
    b = over(simt_h, lambda e, lk: e["hist"].get("HMUL2", 0) >= 1 and hfma_ok(e.get("hfma2_lines", []))
             and e["hist"].get("FFMA.FTZ", 0) <= 2 and nonftz(e["hist"], "FFMA") == 0 and nonftz(e["hist"], "FADD") == 0
             and e["hist"].get("FMUL", 0) + e["hist"].get("FMUL.FTZ", 0) == 0
             and (rn_cvt(e["hist"], "F2F.F16.F32") or rn_cvt(e["hist"], "F2FP.F16.F32")))
    shfl_bad = []
    for lk, per in res["per_lib"].items():
        for m in (1, 2, 3):
            e = per.get(f"simt_half_M{m}", {})
            if e.get("present") and e["hist"].get("SHFL.DOWN", 0) != 5 * m:
                shfl_bad.append(f"{lk}:simt_half_M{m}:{e['hist'].get('SHFL.DOWN', 0)}")
    chk["SASS_SIMT_F16"] = {"desc": "gemm_4bit_simt<half,M=1..3>: fp16 HMUL2 products; every HFMA2 is a*b+(-0) or a "
                                    "constant move; no fp32 FMUL; FFMA.FTZ <= 2 (nested-absmax scale only); FADD.FTZ "
                                    "accumulation; exactly 5*M SHFL.DOWN (one 5-step tree per row); RN F2F/F2FP casts",
                            "violations": b + shfl_bad,
                            "passed": not b and not shfl_bad and all_present(simt_h)}
    simt_b = [f"simt_bf16_M{m}" for m in (1, 2, 3)]
    b = over(simt_b, lambda e, lk: (e["hist"].get("HMUL2.BF16_V2", 0) >= 1 and hfma_ok(e.get("hfma2_lines", [])))
             if not lk.endswith("sm_75") else (e["hist"].get("FMUL.FTZ", 0) >= 1 and nonftz(e["hist"], "FMUL") == 0))
    chk["SASS_SIMT_BF16"] = {"desc": "gemm_4bit_simt<bf16,M=1..3>: sm_120 HMUL2.BF16_V2 products (HFMA2.BF16 only with "
                                     "-0 addend); sm_75 emulates bf16 products with FMUL.FTZ + integer RN",
                             "violations": b, "passed": not b and all_present(simt_b)}
    return res


# ============================================================ contracts
def leaf_fields(c):
    out = []
    for sec, v in c.items():
        if isinstance(v, dict) and "value" in v and "ev" in v:
            out.append((sec,))
        elif isinstance(v, dict):
            for f in v:
                out.append((sec, f))
    return out


def get(c, p):
    for k in p:
        c = c[k]
    return c


def build_instance(spec, cid, desc, cites, sass_ok, gpu_ids):
    inst = {"schema_version": "0.2-b00", "contract_id": cid, "status": "EXTRACTED", "description": desc}
    prov, rich = {}, {}
    for p in leaf_fields(spec):
        node = get(spec, p)
        if len(p) == 1:
            inst[p[0]] = node["value"]
        else:
            inst.setdefault(p[0], {})[p[1]] = node["value"]
        ev = node["ev"]
        src = [cites[t[4:]]["url"] for t in ev if t.startswith("src:") and t[4:] in cites]
        sass = [t[5:] for t in ev if t.startswith("sass:")]
        spec_ = [CS.SPECS[t[5:]] for t in ev if t.startswith("spec:") and t[5:] in CS.SPECS]
        cpu = [t[4:] for t in ev if t.startswith("cpu:")]
        gt = [t[5:] for t in ev if t.startswith("test:")]
        na = [t[3:] for t in ev if t.startswith("na:")]
        unk = [t[8:] for t in ev if t.startswith("unknown:")]
        inf = [t[9:] for t in ev if t.startswith("inferred:")]
        env = [t[4:] for t in ev if t.startswith("env:")]
        ptr = "/" + "/".join(p)
        if node["value"] == "UNKNOWN":
            basis = "NOT_APPLICABLE" if na else "UNKNOWN"
        elif node["value"] == "NOT_APPLICABLE" and na:
            basis = "NOT_APPLICABLE"
        elif env:
            basis = "OBSERVED_ON_TARGET"
        else:
            basis = "INFERRED_FROM_CITED" if inf else "STATED_IN_SOURCE" if src else "SPEC_ONLY" if spec_ else "NONE"
        kind = "SOURCE_CODE" if src else ("DIRECT_TEST" if (sass or cpu or env) else ("SPEC_DOCUMENT" if spec_ else "NONE"))
        if basis == "INFERRED_FROM_CITED" and not src:
            kind = "INFERRED"
        note = "; ".join(x for x in [
            f"basis={basis}",
            ("NOT_APPLICABLE: " + " | ".join(na)) if na else "",
            ("OBSERVED_ON_TARGET: " + " | ".join(env)) if env else "",
            ("UNKNOWN: " + " | ".join(unk)) if unk else "",
            ("INFERRED: " + " | ".join(inf)) if inf else "",
            ("static SASS check(s) on the shipped 0.51.0 wheel: " + ", ".join(sass)) if sass else "",
            ("CPU test(s): " + ", ".join(cpu)) if cpu else "",
            ("spec: " + " | ".join(spec_)) if spec_ else "",
            ("direct test pending: " + ", ".join(gt) + " (jobs/B01/gpu_contract_tests.py)") if gt else ""] if x)
        prov[ptr] = {"kind": kind, "ref": " ".join(src) if src else (", ".join(sass + cpu) or (spec_[0] if spec_ else "none")),
                     "note": note}
        rich[ptr] = {"value": node["value"], "basis": basis, "source": [t[4:] for t in ev if t.startswith("src:")],
                     "source_urls": src, "sass_checks": sass, "sass_checks_passed": all(sass_ok.get(s, False) for s in sass),
                     "cpu_tests": cpu, "spec": [t[5:] for t in ev if t.startswith("spec:")], "gpu_tests_pending": gt,
                     "not_applicable": na, "unknown": unk, "inferred": inf, "observed_on_target": env,
                     "unresolved": [t for t in ev if (t.startswith("src:") and t[4:] not in cites) or
                                    (t.startswith("spec:") and t[5:] not in CS.SPECS) or
                                    (t.startswith("test:") and t[5:] not in gpu_ids) or
                                    (t.startswith("sass:") and t[5:] not in sass_ok)]}
    inst["provenance"] = prov
    inst["test_vector_refs"] = ["B00:R", "B00:CB", "B00:CL", "B00:PO", "B00:XS", "B00:SR", "B01:NF4_BOUNDARY",
                                "B01:SPECIAL"] + sorted(gpu_ids)
    return inst, rich


def _parse_junit(path):
    r = ET.parse(path).getroot()
    ts = r if r.tag == "testsuite" else r.find("testsuite")
    cases = {}
    for tc in ts.iter("testcase"):
        st = "passed"
        for k in ("failure", "error", "skipped"):
            if tc.find(k) is not None:
                st = k
        cases[tc.get("name")] = st
    # parametrized cases name[param]: the base name passes only if every parametrization passed
    base = {}
    for k, st in cases.items():
        if "[" in k:
            b = k.split("[")[0]
            base[b] = st if base.get(b, "passed") == "passed" else base[b]
    for b, st in base.items():
        cases.setdefault(b, st)
    return {"tests": int(ts.get("tests")), "failures": int(ts.get("failures")), "errors": int(ts.get("errors")),
            "skipped": int(ts.get("skipped")), "time_s": float(ts.get("time")), "cases": cases}


CPU_CMP = r'''
import json, sys, torch
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import bitsandbytes as bnb, bitsandbytes.functional as F
import bnb_nf4_reference as R
import b00_inputs as BI
out = {"bitsandbytes_version": bnb.__version__, "bitsandbytes_file": bnb.__file__,
       "note": "CPU/default backend of the same wheel: quantize_4bit = torch bucketize on fp32 midpoints (default/ops.py), "
               "dequantize_4bit = csrc/cpu_ops.cpp. This is NOT the CUDA kernel; mismatches are expected and are "
               "attributed below.", "cases": {}}
torch.manual_seed(20261212)
sets = {"random_normal": lambda dt: torch.randn(64 * 300 + 7).to(dt), "nf4_boundary": lambda dt: R.nf4_boundary_vectors(dt)[0],
        "special": lambda dt: R.special_value_blocks(dt)[0], "b00_values": lambda dt: BI.b00_values(dt)}
for dt in (torch.float32, torch.float16, torch.bfloat16):
    for name, mk in sets.items():
        X = mk(dt)
        q, s = F.quantize_4bit(X, blocksize=64, quant_type="nf4")
        p, a, sc, c = R.quantize_nf4(X)
        cb = R.unpack_nibbles(q.flatten(), X.numel())
        mism = torch.nonzero(cb != c).flatten()
        am_mism = int((R.bits32(s.absmax) != R.bits32(a)).sum())
        d_bnb = F.dequantize_4bit(q, s)
        d_ref_same_codes = R.dequantize_nf4(q.flatten(), s.absmax, tuple(X.shape), dt)
        deq_m = int((d_bnb.reshape(-1).float().view(torch.int32) != d_ref_same_codes.reshape(-1).float().view(torch.int32)).sum())
        # attribution: thresholds where fp32((lut[i]+lut[i+1])/2) != correctly rounded literal
        lut = R.NF4_LUT
        mids = (lut[:-1] + lut[1:]) / 2
        diff_thr = [i for i in range(15) if R.bits32(mids[i]) != R.bits32(R.NF4_THRESHOLDS[i])]
        scaled = sc
        near = torch.zeros_like(c, dtype=torch.bool)
        for i in diff_thr:
            lo = torch.minimum(mids[i], R.NF4_THRESHOLDS[i]); hi = torch.maximum(mids[i], R.NF4_THRESHOLDS[i])
            near |= (scaled >= lo) & (scaled <= hi)
        nonfinite_block = torch.zeros_like(c, dtype=torch.bool)
        xb = X.float().flatten()
        nb = -(-X.numel() // 64)
        for b in range(nb):
            blk = xb[b * 64:(b + 1) * 64]
            if (~torch.isfinite(blk)).any() or (a[b] == 0) or (blk.abs() < 2**-126).any():
                nonfinite_block[b * 64:(b + 1) * 64] = True
        tail = torch.zeros_like(c, dtype=torch.bool)
        if X.numel() % 64:
            tail[(nb - 1) * 64:] = True
        mm = mism
        out["cases"][f"{name}:{str(dt).split('.')[-1]}"] = {
            "n": X.numel(), "code_mismatch": int(mm.numel()), "absmax_bit_mismatch": am_mism,
            "dequant_same_codes_bit_mismatch": deq_m,
            "mismatch_attributed_threshold_literal_vs_fp32_midpoint": int(near[mm].sum()),
            "mismatch_in_nonfinite_zero_or_subnormal_blocks": int((nonfinite_block[mm] & ~near[mm]).sum()),
            "mismatch_in_partial_tail_block_true_division": int((tail[mm] & ~near[mm] & ~nonfinite_block[mm]).sum()),
            "mismatch_unattributed": int((~near[mm] & ~nonfinite_block[mm] & ~tail[mm]).sum()),
            "thresholds_where_fp32_midpoint_differs_from_kernel_literal": diff_thr}
print(json.dumps(out))
'''


def cpu_backend_compare(d):
    open(os.path.join(d, "_cpu_cmp.py"), "w").write(CPU_CMP)
    env = dict(os.environ, HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH="")
    r = sh([sys.executable, os.path.join(d, "_cpu_cmp.py"), SITE, HERE], env=env, cwd=d)
    os.remove(os.path.join(d, "_cpu_cmp.py"))
    open(os.path.join(d, "cpu_backend_compare.log"), "w").write(r.stdout[-20000:] + "\n--- stderr ---\n" + r.stderr[-20000:])
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e), "rc": r.returncode}


# ============================================================ main
def main():
    stamp = sys.argv[1] if len(sys.argv) > 1 else None
    d = run_dir("B01", stamp)
    t0 = time.time()
    T = {}
    log("run dir", d)
    info, libs = ensure_inputs()
    log("clone", info["clone"])
    T["inputs"] = round(time.time() - t0, 1)

    cfg = {"backend": "bitsandbytes", "version": CS.PINNED_TAG, "commit": CS.PINNED_COMMIT, "quant_type": "nf4",
           "blocksize": 64, "primary_path": "CUDA gemm_4bit_simt fp16, M<=3, compress_statistics=False",
           "variants": sorted(CS.VARIANTS), "b00_run": os.path.relpath(B00_RUN, ROOT), "cpu_only": True}
    write_manifest(d, "B01", ["W0-01", "W0-04 (B00 run 20261212T144608Z)"], cfg,
                   {"source_sha256": {f: sha256_file(os.path.join(HERE, f)) for f in SRC},
                    "b00_artifacts": {f: sha256_file(os.path.join(B00_RUN, f)) for f in
                                      ("kernel_contract.schema.json", "gate_evidence.json", "adversarial_vectors.npz")},
                    "pinned_inputs": info,
                    "jsonschema_version": __import__("importlib.metadata").metadata.version("jsonschema")})

    # ---- citations
    cites, bad_cites = resolve_cites()
    log("citations resolved", len(cites), "unresolved", bad_cites)
    # ---- SASS
    t1 = time.time()
    sres = sass_checks(libs, d)
    sass_ok = {k: v["passed"] for k, v in sres["checks"].items()}
    json.dump(sres, open(os.path.join(d, "sass_checks.json"), "w"), indent=1, default=str)
    log("SASS checks", sass_ok)
    T["sass"] = round(time.time() - t1, 1)

    # ---- contracts
    schema = B00S.build_schema()
    json.dump(schema, open(os.path.join(d, "kernel_contract.schema.json"), "w"), indent=1)
    gpu_ids = set(CS.GPU_TESTS)
    prim_spec = CS.primary()
    prim, rich = build_instance(prim_spec, "bnb-0.51.0-nf4-bs64-cuda-fp16-simt-m1to3", CS.DESCRIPTION, cites, sass_ok, gpu_ids)
    V = jsonschema.Draft202012Validator(schema)
    errs = {"primary": [e.message for e in V.iter_errors(prim)]}
    json.dump(prim, open(os.path.join(d, "native_kernel_contract.json"), "w"), indent=1)
    os.makedirs(os.path.join(d, "contract_variants"), exist_ok=True)
    rich_all = {"primary": rich}
    for vname, fn in CS.VARIANTS.items():
        vi, vr = build_instance(fn(prim_spec), f"bnb-0.51.0-nf4-bs64-cuda-{vname}",
                                CS.DESCRIPTION + f" VARIANT {vname}.", cites, sass_ok, gpu_ids)
        errs[vname] = [e.message for e in V.iter_errors(vi)]
        json.dump(vi, open(os.path.join(d, "contract_variants", f"{vname}.json"), "w"), indent=1)
        rich_all[vname] = vr
    json.dump(rich_all, open(os.path.join(d, "field_evidence.json"), "w"), indent=1)
    log("schema errors", {k: len(v) for k, v in errs.items()})

    # ---- CPU backend comparison (same wheel, CPU ops; NOT the CUDA kernel)
    t2 = time.time()
    cpu_cmp = cpu_backend_compare(d)
    json.dump(cpu_cmp, open(os.path.join(d, "cpu_backend_compare.json"), "w"), indent=1)
    log("cpu backend compare", {k: (v["code_mismatch"], v["mismatch_unattributed"]) for k, v in cpu_cmp.get("cases", {}).items()})
    T["cpu_compare"] = round(time.time() - t2, 1)

    # ---- copy sources, pytest
    os.makedirs(os.path.join(d, "src"), exist_ok=True)
    for f in SRC + ["b00_inputs.py"]:
        shutil.copy(os.path.join(HERE, f), os.path.join(d, "src", f))
    t3 = time.time()
    junit = os.path.join(d, "test_junit.xml")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", B01_RUN_DIR=d, B01_SCRATCH=SCR, HF_HUB_OFFLINE="1")
    p = sh([sys.executable, "-m", "pytest", "-v", "-p", "no:cacheprovider", "--junitxml", junit,
            os.path.join(HERE, "test_b01.py")], env=env, cwd=d)
    open(os.path.join(d, "test_log.txt"), "w").write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    tests = _parse_junit(junit)
    log("pytest", {k: v for k, v in tests.items() if k != "cases"})
    T["tests"] = round(time.time() - t3, 1)

    # ---- GPU test definitions (static: import + registry; nothing executed)
    sys.path.insert(0, HERE)
    import gpu_contract_tests as GT  # noqa: E402
    gt_defined = sorted(GT.TESTS)
    gt_missing = sorted(gpu_ids - set(gt_defined))

    # ---- evaluate
    m = evaluate(prim, rich_all, cites, bad_cites, sass_ok, errs, tests, gt_defined, gt_missing, info, cpu_cmp)
    crit = m.pop("criteria")
    status = "PASS" if all(c["passed"] for c in crit) else "FAIL"
    T["total"] = round(time.time() - t0, 1)
    m["timing_s"] = T
    write_source_links(d, cites, bad_cites, sres, info)
    md = gate_md(status, crit, m, d, info, cpu_cmp, sres)
    open(os.path.join(d, "B01_GATE.md"), "w").write(md)
    open(os.path.join(d, "report.md"), "w").write(md)
    open(os.path.join(d, "run_log.txt"), "w").write("\n".join(LOG) + "\n")
    arts = ["native_kernel_contract.json", "source_links.md", "B01_GATE.md", "report.md", "field_evidence.json",
            "sass_checks.json", "cpu_backend_compare.json", "cpu_backend_compare.log", "kernel_contract.schema.json",
            "test_junit.xml", "test_log.txt", "run_log.txt", "job_manifest.json"] + \
           [os.path.join("contract_variants", f"{v}.json") for v in CS.VARIANTS] + [os.path.join("src", f) for f in SRC]
    write_gate(d, "B01", "B1 — backend contract", status, crit, m,
               "bitsandbytes 0.51.0 NF4/bs64 CUDA: contract extracted from the pinned tag and checked statically against "
               "the SASS in the shipped wheel; every primary-contract field links to pinned source. CUDA kernels were "
               "not executed (CPU-only); semantics that need execution are labelled and covered by pending GPU tests. "
               "PASS only if every criterion holds.", arts)
    log("GATE", status)
    return status


def evaluate(prim, rich_all, cites, bad_cites, sass_ok, errs, tests, gt_defined, gt_missing, info, cpu_cmp):
    pr = rich_all["primary"]
    fields = sorted(pr)
    n = len(fields)
    # environment facts (native_available_on_target) are observed on this target, not stated in the bnb source;
    # they must carry a passing CPU probe test instead
    env_fields = [f for f in fields if pr[f]["basis"] == "OBSERVED_ON_TARGET"]
    no_src = [f for f in fields if not pr[f]["source_urls"] and not (f in env_fields and pr[f]["cpu_tests"])]
    no_link = [f for f in fields if not pr[f]["source_urls"] and not pr[f]["sass_checks"] and not pr[f]["cpu_tests"]]
    unresolved = {v: {f: r["unresolved"] for f, r in rr.items() if r["unresolved"]} for v, rr in rich_all.items()}
    unresolved = {k: v for k, v in unresolved.items() if v}
    sass_fail = sorted({s for rr in rich_all.values() for r in rr.values() for s in r["sass_checks"] if not sass_ok.get(s)})
    cpu_names = set(tests["cases"])
    cpu_missing = sorted({t for rr in rich_all.values() for r in rr.values() for t in r["cpu_tests"]
                          if tests["cases"].get(t) != "passed"})
    basis = {}
    for f in fields:
        basis[pr[f]["basis"]] = basis.get(pr[f]["basis"], 0) + 1
    unk_primary = [f for f in fields if pr[f]["basis"] == "UNKNOWN"]
    na_primary = [f for f in fields if pr[f]["basis"] == "NOT_APPLICABLE"]
    unlabelled = [f for f in fields if pr[f]["basis"] in ("NONE",)]
    sem_sections = ("/code_rounding", "/scale", "/zero_point", "/weight_code/codebook", "/code_clamp")
    sem_fields = [f for f in fields if f.startswith(sem_sections)]
    sem_unlabelled = [f for f in sem_fields if pr[f]["basis"] == "UNKNOWN" or (pr[f]["basis"] == "SPEC_ONLY")]
    boundary = [f for f in fields if f.startswith(("/accumulation", "/code_clamp", "/nonfinite_policy",
                                                  "/epilogue/output_saturation", "/epilogue/output_cast_rounding",
                                                  "/scale/overflow", "/scale/underflow", "/scale/zero_scale_policy"))]
    boundary_bad = [f for f in boundary if pr[f]["basis"] != "NOT_APPLICABLE" and not (
        pr[f]["source_urls"] and (pr[f]["cpu_tests"] or pr[f]["gpu_tests_pending"] or pr[f]["sass_checks"]))]
    layout_secs = ("/packing", "/grouping", "/padding", "/tiling", "/alignment", "/metadata_layout",
                   "/dequant/operation_order", "/dequant/location", "/epilogue/steps")
    layout = [f for f in fields if f.startswith(layout_secs)]
    layout_unknown = [f for f in layout if pr[f]["basis"] == "UNKNOWN"]
    var_unknown = {v: sorted(f for f, r in rr.items() if r["basis"] == "UNKNOWN") for v, rr in rich_all.items() if v != "primary"}
    claims_verified = prim["status"] == "VERIFIED" or prim["backend"]["native_available_on_target"] is True
    runtime_fields_without_pending = [f for f in fields if f.startswith(("/accumulation/product_dtype", "/accumulation/reduction_order",
                                                                         "/code_rounding/quotient_computation",
                                                                         "/code_rounding/rule", "/dequant/operation_order"))
                                      and not pr[f]["gpu_tests_pending"]]
    tests_ok = tests["failures"] == 0 and tests["errors"] == 0 and tests["skipped"] == 0 and tests["tests"] > 0
    schema_ok = all(not v for v in errs.values())
    cpu_unattr = {k: v["mismatch_unattributed"] for k, v in cpu_cmp.get("cases", {}).items()}
    crit = [
        {"id": "TC-B01-01", "desc": "provenance: pinned clone == tag 0.51.0 == recorded sha; every citation resolves to a "
                                    "file:line permalink at that sha; every primary-contract field links to pinned source; "
                                    "build flags / compiler / archs pinned (CMake + CI + wheel SASS); all referenced SASS checks pass",
         "passed": bool(info["clone"]["matches_pinned"] and info["clone"]["worktree_clean"] and not bad_cites and not no_src
                        and not unresolved and not sass_fail and sass_ok.get("SASS_ARCH_LIST") and sass_ok.get("SASS_COMPILER_STRINGS"))},
        {"id": "TC-B01-02", "desc": "rounding/scale semantics: every primary field carries an explicit basis label "
                                    "(STATED_IN_SOURCE / INFERRED_FROM_CITED / NOT_APPLICABLE / OBSERVED_ON_TARGET / UNKNOWN); no rounding/scale/"
                                    "zero-point/codebook field is UNKNOWN or spec-only; threshold literals match the shipped "
                                    "SASS; CPU tests of the rounding model pass",
         "passed": bool(not unlabelled and not sem_unlabelled and sass_ok.get("SASS_Q4_THRESH") and sass_ok.get("SASS_Q4_RCP")
                        and all(tests["cases"].get(t) == "passed" for t in ("test_threshold_vs_midpoint", "test_tie_goes_low",
                                                                             "test_tree_equals_threshold_count")))},
        {"id": "TC-B01-03", "desc": "accumulator/saturation/non-finite/output-cast fields are source-backed AND testable "
                                    "(a passing CPU test, a passing SASS check or a defined GPU test); SIMT accumulation "
                                    "order emulated and cross-checked by two independent implementations",
         "passed": bool(not boundary_bad and tests["cases"].get("test_simt_vector_equals_scalar") == "passed"
                        and sass_ok.get("SASS_SIMT_F16") and not gt_missing)},
        {"id": "TC-B01-04", "desc": "byte + execution semantics of the primary path complete: no UNKNOWN in packing/"
                                    "grouping/padding/tiling/alignment/metadata/op-order/epilogue fields (N/A allowed); "
                                    "packing/tail tests pass; other dispatch paths have their own contract files with "
                                    "UNKNOWNs explicitly listed",
         "passed": bool(not layout_unknown and tests["cases"].get("test_packing_high_nibble_first") == "passed"
                        and tests["cases"].get("test_odd_tail_padding_code") == "passed" and schema_ok)},
        {"id": "TC-B01-05", "desc": "no native-kernel claim without a real backend run: contract status EXTRACTED (not "
                                    "VERIFIED), native_available_on_target false here, every runtime-dependent field names "
                                    "a pending GPU test, GPU tests defined; software-only scope = bnb_nf4_reference.py",
         "passed": bool(not claims_verified and not runtime_fields_without_pending and not gt_missing and gt_defined)},
        {"id": "SCHEMA", "desc": "native_kernel_contract.json and all variant contracts validate against the B00 schema",
         "passed": schema_ok},
        {"id": "ALL_TESTS", "desc": "every CPU test passes (no failures/errors/skips)", "passed": tests_ok},
    ]
    return {"criteria": crit, "n_primary_fields": n, "basis_counts_primary": basis, "unknown_primary": unk_primary,
            "not_applicable_primary": na_primary, "fields_without_source": no_src, "fields_without_any_link": no_link,
            "unresolved_tokens": unresolved, "sass_checks": sass_ok, "sass_failed_referenced": sass_fail,
            "cpu_tests_missing_or_failed": cpu_missing, "boundary_fields_not_testable": boundary_bad,
            "layout_unknown_primary": layout_unknown, "variant_unknown_fields": var_unknown,
            "runtime_fields_without_pending_gpu_test": runtime_fields_without_pending, "gpu_tests_defined": gt_defined,
            "gpu_tests_missing": gt_missing, "schema_errors": errs,
            "tests": {k: v for k, v in tests.items()}, "cpu_backend_mismatch_unattributed": cpu_unattr,
            "n_citations": len(cites), "unresolved_citations": bad_cites}


def write_source_links(d, cites, bad, sres, info):
    L = ["# B01 source links — bitsandbytes 0.51.0 (pinned)", "",
         f"Repository: {CS.REPO}  ", f"Tag: `{CS.PINNED_TAG}` → commit `{CS.PINNED_COMMIT}` ({info['clone']['commit_date']})  ",
         f"Clone matches pinned sha: **{info['clone']['matches_pinned']}**, worktree clean: {info['clone']['worktree_clean']}  ",
         f"Wheel: `{info['wheel']['file']}` sha256 `{info['wheel']['sha256']}` ({info['wheel']['bytes']} bytes)  ",
         f"Tools: {info['tools']}", "",
         "Every permalink below was resolved by `run.py` by searching the needle in the pinned clone; `sha256` is the hash "
         "of the cited line range. Unresolved citations: " + (str(bad) if bad else "none") + ".", "",
         "| id | file:lines | first line |", "|---|---|---|"]
    for cid, c in sorted(cites.items()):
        fl = c["first_line"].replace("|", "\\|")
        L.append(f"| {cid} | [{c['path']}:{c['line_start']}-{c['line_end']}]({c['url']}) | `{fl}` |")
    L += ["", "## Specification documents (cited for instruction semantics; not fetched by this run)", ""]
    L += [f"- **{k}** — {v}" for k, v in CS.SPECS.items()]
    L += ["", "## Static SASS checks on the shipped wheel (cuobjdump; no execution)", "",
          "| check | passed | description |", "|---|---|---|"]
    for k, v in sres["checks"].items():
        L.append(f"| {k} | {v['passed']} | {v['desc']} |")
    L += ["", "Arch list per library: `" + json.dumps(sres["checks"]["SASS_ARCH_LIST"]["arch_list"]) + "`", "",
          "## Pending direct GPU tests (jobs/B01/gpu_contract_tests.py)", ""]
    L += [f"- **{k}** — {v}" for k, v in CS.GPU_TESTS.items()]
    open(os.path.join(d, "source_links.md"), "w").write("\n".join(L) + "\n")


def gate_md(status, crit, m, d, info, cpu_cmp, sres):
    L = [f"# B01 — Native Kernel Arithmetic Contract (bitsandbytes 0.51.0 NF4/bs64, CUDA) — gate B1: **{status}**", "",
         f"Run dir: `{os.path.relpath(d, ROOT)}` · job W1-05 · wave 1 · track KCQ · CPU only · "
         f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}", "",
         "## Question",
         "Which exact arithmetic, rounding, packing and execution order does a real 4-bit backend implement, so that "
         "KCQ can be bit-faithful to it?", "",
         "## Scope and honesty statement",
         "- Backend: bitsandbytes **0.51.0** (tag → `" + CS.PINNED_COMMIT + "`), NF4, blocksize 64, CUDA build in the "
         "PyPI wheel (sha256 `" + info["wheel"]["sha256"][:16] + "…`).",
         "- **Primary contract** (`native_kernel_contract.json`): `Linear4bit` inference with fp16 activations and "
         "M = rows(A) ≤ 3 (C dispatch always selects the fused SIMT kernel), compress_statistics=False, K % 64 == 0. "
         "Variants (`contract_variants/`): nested absmax, bf16, sm80 MMA, sm75 MMA, dequant+cuBLAS fallback.",
         "- Evidence = pinned source (file:line permalinks) + static checks on the SASS that ships in the wheel. "
         "**No CUDA kernel was executed** (no GPU in this job). Status is `EXTRACTED`, not `VERIFIED`; runtime-dependent "
         "fields name pending tests in `gpu_contract_tests.py` (run on Kaggle in B02 or a follow-up).",
         "- The CPU/default backend of the same wheel was executed and compared with the reference; it is a different "
         "implementation and is reported only as such.", "",
         "## Criteria", "", "| id | passed | criterion |", "|---|---|---|"]
    L += [f"| {c['id']} | {'yes' if c['passed'] else 'NO'} | {c['desc']} |" for c in crit]
    L += ["", "## Measured",
          f"- Primary fields: {m['n_primary_fields']}; basis counts {m['basis_counts_primary']}; fields without a source "
          f"link: {m['fields_without_source']}; UNKNOWN (not N/A): {m['unknown_primary']}.",
          f"- Citations resolved: {m['n_citations']}, unresolved: {m['unresolved_citations']}; unresolved evidence tokens: "
          f"{m['unresolved_tokens'] or 'none'}.",
          f"- SASS checks: {m['sass_checks']}.",
          f"- CPU tests: {m['tests']['tests']} run, {m['tests']['failures']} failures, {m['tests']['errors']} errors, "
          f"{m['tests']['skipped']} skipped.",
          f"- Variant UNKNOWN fields (explicit): " + "; ".join(f"{k}: {len(v)} ({', '.join(v[:6])}{'…' if len(v) > 6 else ''})"
                                                          for k, v in m["variant_unknown_fields"].items()),
          f"- GPU tests defined (pending): {m['gpu_tests_defined']}.", "",
          "## Contract summary (primary path, fp16)",
          "1. **Quantize** (`kQuantizeBlockwiseSmall<half,64,NF4>`): x→fp32 (exact); absmax = NaN-ignoring max of "
          "FTZ|x| over the 64-block (zero padding of a partial last flat block participates); r = **MUFU.RCP(absmax)** "
          "(rcp.approx.ftz, ≤1 ulp, not IEEE); v = FMUL.FTZ(x, r); code = #{i : v > T_i} over 15 fp32 thresholds "
          "(strict >, ties → lower code, NaN → 0). absmax stored fp32.",
          "2. **Pack**: byte j = code[2j]<<4 | code[2j+1] over the flat row-major [N,K] tensor, shape [(N·K+1)//2, 1]; "
          "odd tail low nibble = code of a padded 0 (7, or 0 if absmax = 0).",
          "3. **Fused GEMM** (`gemm_4bit_simt<half,M>`): lut_f16 = RN(lut); s_f16 = RN(absmax); w = RN_f16(lut_f16·s_f16); "
          "p = RN_f16(a·w) (**products rounded to fp16**); lane l accumulates (p[2i]+p[2i+1]) in fp32 (FTZ) over its "
          "K-slices [g·1024+32l, +32); lanes combined by shfl_down 16,8,4,2,1; out = RN_f16(acc + float(bias)).",
          "4. **dequantize_4bit / MMA / fallback**: w = RN_T(FMUL.FTZ(lut_f32, absmax_f32)) — a single rounding, so the "
          "fused SIMT weights (double rounding via fp16 scale) are **not** bit-identical to `dequantize_4bit` weights.",
          "5. **Nested absmax**: fused kernels FFMA(code8[q], absmax2, offset) (one rounding) vs dequantize_4bit/fallback "
          "fp32 mul then torch add (two roundings).", "",
          "## Findings that correct earlier notes",
          "- 0.51.0 Linear4bit/matmul_4bit no longer calls `gemv_4bit` (`kgemm_4bit_inference_naive`) on CUDA; inference "
          "goes through `gemm_4bit` → fused SIMT (M≤3, M≤4 floor), MMA (sm75 fp16 / sm80+), or dequant+F.linear "
          "(M>1536, K%bs≠0, heuristic). The fp16 absmax cast now happens in the SIMT kernel (`broadcast_vec2`).",
          "- Normalisation is x·(1/absmax), but the reciprocal is MUFU.RCP under `--use_fast_math`, not an IEEE "
          "reciprocal; all fp32 ops are FTZ.",
          "- 4 of the 15 NF4 thresholds (T0, T8, T12, T14) round differently if the decimal literal is parsed via fp64 "
          "(double rounding) — the SASS immediates confirm the direct decimal→fp32 values. 4 thresholds (T1, T3, T4, T8) "
          "lie ½ ulp above the exact LUT midpoint, so the encoder is a threshold table, not exactly nearest-codebook.",
          "- transformers 5.27.1 `BitsAndBytesConfig` defaults: bnb_4bit_use_double_quant=False, quant_type='fp4' "
          "(bnb's own Linear4bit/Params4bit default compress_statistics=True).", "",
          "## CPU backend of the same wheel vs reference (NOT the CUDA kernel)", "",
          "| case | n | code mismatch | threshold-literal attributed | non-finite/zero/subnormal blocks | tail | unattributed | absmax bit mismatch |",
          "|---|---|---|---|---|---|---|---|"]
    for k, v in cpu_cmp.get("cases", {}).items():
        L.append(f"| {k} | {v['n']} | {v['code_mismatch']} | {v['mismatch_attributed_threshold_literal_vs_fp32_midpoint']} | "
                 f"{v['mismatch_in_nonfinite_zero_or_subnormal_blocks']} | {v['mismatch_in_partial_tail_block_true_division']} | "
                 f"{v['mismatch_unattributed']} | {v['absmax_bit_mismatch']} |")
    L += ["", "## Limitations",
          "- No GPU: MUFU.RCP bit patterns, fp16/bf16 hardware rounding, FTZ behaviour and the SIMT accumulation order "
          "are taken from source + SASS + PTX spec and are **pending direct tests** (GT-*).",
          "- The MMA (tensor-core) and cuBLAS paths have hardware/library-defined accumulation order: their contract files "
          "keep those fields UNKNOWN; KCQ on those paths is restricted to tolerance-based (non-bit-exact) diagnostics.",
          "- Which libbitsandbytes_cuda*.so is loaded depends on the Kaggle torch CUDA version (recorded by GT-ENV). "
          "SASS was checked for sm_75 and sm_120 in all eight CUDA libraries present.",
          "- Spec documents are cited, not fetched.", "",
          "## Decision",
          f"Gate B1: **{status}**. " + ("One backend (bnb 0.51.0 NF4/bs64 CUDA, primary SIMT fp16 path) has a complete, "
                                       "source-backed contract; it is EXTRACTED, not VERIFIED — B02 must run "
                                       "gpu_contract_tests.py before any bit-exactness claim." if status == "PASS" else
                                       "See failing criteria; KCQ must not consume this contract as complete."), "",
          f"Timing (s): {m.get('timing_s')}", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
    sys.exit(0)
