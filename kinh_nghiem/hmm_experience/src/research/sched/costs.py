"""Cost and memory model for CPU jobs (research/reports/CHIEN_LUOC_CHIA_VIEC.md, tầng C1).
Estimates come from MEASUREMENTS, in this order: (1) research/sched/observed.jsonl (per-job wall + peak RSS written by the
CPU runner and appended at collect time), (2) research/registry/runs.jsonl (`compute.minutes` of every past run),
(3) a conservative prior. Nothing here changes results; it only decides WHERE and HOW jobs run."""
import os, json, re, statistics, collections

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REG = os.path.join(ROOT, "research", "registry", "runs.jsonl")
OBS = os.path.join(ROOT, "research", "sched", "observed.jsonl")
MODULE_TAG = {"e53_v4": "E53", "e52_v3": "E52", "e41_regime": "E41", "e38_selector": "E38", "e07_motionev": "E18", "e21_offline": "E37", "e15_vmodels": "E18c", "e14_jist": "B10", "e17_seqvlad": "B11",
              "e19_sanity": "E35", "e20_null": "E36", "e13_vprior": "E18b", "fallback_nll": "FB", "e06_lag": "E32",
              "b14_doan": "B14", "b13_mpf": "B13", "b12_seqnet": "B12", "b15_casevpr": "B15", "e54_t3": "E54", "v8_diag": "V8D", "v8_metric": "V8M", "v8_p7": "V8D", "v9_fil": "V9F", "v9_mech": "V9E", "v9_learn": "V91"}
# fraction of an experiment's time spent in calibration grid searches (parallelised exactly by hmmloc/exp/par.py);
# measured 29/11 on E18 qut-sb / 4s3 (serial vs HMMLOC_PAR=4, identical outputs) -> see CHIEN_LUOC_CHIA_VIEC.md C3
GRID_FRACTION = {"B13": 0.35, "B14": 0.9, "B15": 0.85, "E53": 0.9, "E53u": 0.95, "E18": 0.9, "E37": 0.6, "E18c": 0.9, "E38": 0.95, "E52": 0.95, "E41": 0.0, "V9F": 0.9, "V9FL": 0.8}
# E38 (selector v2) evaluates the v1 grid plus the extended / new families once: cost relative to E18 of the same
# dataset, measured on local runs (qut-sb, 4s3) on 30/11 until observed.jsonl has Kaggle measurements [S]
RELATIVE = {"V9F": ("E57", 2.0), "V9FL": ("E57", 2.6), "V9E": ("E52", 0.2), "V8D": ("E52", 1.0), "V8M": ("E52", 1.5), "E57": ("E52", 1.3), "B12": ("E52", 2.5), "E54": ("E52", 0.5), "B13": ("E52", 0.6), "B14": ("E52", 0.6), "B15": ("E52", 1.0), "E38": ("E18", 3.0), "E52": ("E38", 1.10), "E53": ("E52", 0.45), "E53u": ("E52", 1.30)}
# V9-4 step 2: one E53 (full mode) per fold on the fitting rows; map-U1 = E53's U1 mode with 2 maps (local stlucia 03/12:
# 81 s vs 75 s user) [H] until observed.jsonl; boreas:all = 19 traversals / 95k frames, boreas:g3n = 1 traversal [H]
MODULE_TAG.update({"v9mm_s2_single": "V9MS", "v9mm_s2_mapu1": "V9MU"}); GRID_FRACTION.update({"V9MS": 0.9, "V9MU": 0.9})
RELATIVE.update({"V9MS": ("E53", 1.0), "V9MU": ("E53", 1.3)})
# V10 (v10_mexp): or2 = E53 on a 2M-node interleaved map (~2x V9MS), zl = E53 fitted on one map traversal (~V9MS) [H]
MODULE_TAG.update({"v10mx_or2": "V10O", "v10mx_zl": "V10Z"}); GRID_FRACTION.update({"V10O": 0.9, "V10Z": 0.9})
RELATIVE.update({"V10O": ("E53", 2.0), "V10Z": ("E53", 1.0)})
# V10-C (v10_fuse '<ds> <kind>:<d1>[+<d2>] <f>') and V10-A2/A3 (v10_mexp2 '<grp> <desc> <arm> <f>') [H]
MODULE_TAG.update({"v10f_or": "V10FO", "v10f_and": "V10FA", "v10f_single": "V10FS", "v10m2_or": "V10O3", "v10m2_s": "V10Z"})
GRID_FRACTION.update({"V10FO": 0.9, "V10FA": 0.9, "V10FS": 0.9, "V10O3": 0.9})
RELATIVE.update({"V10FO": ("E53", 2.5), "V10FA": ("E53", 1.5), "V10FS": ("E53", 1.0), "V10O3": ("E53", 3.0)})
RELATIVE.update({"V91": ("B12", 1.0), "V91T": ("B12", 2.0), "V91B": ("B12", 1.5)})   # V9-1 (v9_learn): l1 = SeqNet cross-fit on 2 folds (~B12), l1t = + B12 test path, l23 = transformer grid [H] until observed.jsonl
# E53 reuse / E52: local 01/12 cmu 55 s, nord 335 s (contended, peak 6.8 GB at ipar 4) vs E52 Kaggle 288 s / 996 s -> 0.19-0.34, 0.45 kept conservative; E53u / max E52 of its descriptors: cmu 194 s (contended) -> 1.30 kept   # E38: 4s3 203 s vs E18 64.7 s at 4 workers [V]; E52: 4s3 NetVLAD 160.7 s vs E38 154.9 s, ipar 4 [V], HUB grid x1.5 after review -> 1.10
# B14 (Doan HMM, W8) / E52, local pilots 01/12: 4s3 80 s, rc 51 s, oxford 32 s (400-config calibration grid, serial) vs
# E52 Kaggle 4s3 ~160 s -> ~0.3-0.5 (old 400-config grid); final 720-config grid: kitti 50 s local vs E52 161 s -> 0.31;
# 0.6 kept conservative until observed.jsonl has B14 measurements. B13 (MPF, all U1 descriptors, serial grid): nord 370 s
# local (2 threads) vs E52 nord 16.6 min -> 0.37; 0.6 kept (Vmax grid 4 -> 6). B12 (SeqNet/HVPR, torch training on
# CPU): nord 39 min at 2 threads vs E52 nord 16.6 min -> 2.4; 2.5 kept. B15 (CaseVPR backend, 4416-config grid,
# HMMLOC_PAR 2 contended): kitti 106 s vs E52 161 s, 4s3 186 s vs 217 s -> 0.7-0.9 wall; 1.0 kept
# peak resident memory (GB) of ONE serial job; R15: two Boreas jobs OOM-killed in a 30 GB session -> > 13 GB each [V]
MEM_PRIOR_GB = {"boreas": 9.5,  # 30/11 measured with the chunked true_speed: setup 5.7 GB + 3.7 GB per K=7 run (was 16: T x M x 3 matrix)
                 "nclt": 8.0, "msls-cph": 8.0, "msls-sf": 6.0, "oxford": 6.0, "kitti": 4.0}
MEM_DEFAULT_GB = 3.0
# PROTOCOL v8 DRAFT G4 (V9-8): "nclt:g4" = map 2012-01-08 + 15 query sessions (~77 k query frames) against the 8 standard NCLT
# queries (38.9 k) -> time x2.0 (cost ~ query frames), memory x1.4 (query descriptors + positives) [H until observed.jsonl has G4 runs]
DS_SCALE = {"nclt:g4": (2.0, 1.4)}
RELATIVE["E53f"] = ("E52", 1.1)   # E53 full mode (KEY not in e53_e52sel.json: the E52 grid is re-run) ~ E52 + E53 extras [H]
GRID_FRACTION["E53f"] = 0.95
DS_SCALE.update({"boreas:all": (1.5, 3.0), "boreas:g3n": (0.15, 0.6)})


def _ds_scale(cmd, k):
    return max([v[k] for key, v in DS_SCALE.items() for t in cmd.split() if t == key or t.startswith(key + ":")] or [1.0])


EXTRA_PER_WORKER = 0.5          # each extra fork worker allocates its own posteriors: + 50 % of the base job [H]


def parse(cmd):
    """'hmmloc.exp.e07_motionev boreas:8 netvlad 0' -> (tag, base dataset, descriptor)."""
    p = cmd.split(); mod = p[0].split(".")[-1]
    ds = p[1] if len(p) > 1 else ""; desc = p[2] if len(p) > 2 else ""
    if mod == "e41_regime" and len(p) > 2: ds, desc = p[2].split(":")[:2]       # '<out.json> <ds:desc[:seed]>'
    if mod in ("v8_diag", "v8_metric", "v8_p7") and len(p) > 3: ds, desc = p[2], p[3]   # '<sub> <ds> <desc>' (V8 pilots)
    if mod == "v9_mech" and len(p) > 3: ds, desc = p[2], p[3]                           # V9-6: '<sub> <ds> <desc> <seed>'
    if mod == "v9_fil" and len(p) > 3: ds, desc = p[2], p[3]                           # V9-3: '<sub> <ds> <desc> [k]'
    if mod == "v9_caseseq" and len(p) > 3: ds, desc = p[2], (p[4] if len(p) > 4 else "caseseq")   # V9-2: '<check|rho> <ds> <seed> [desc]'

    if mod == "v9_multimap" and len(p) > 4 and p[3] in ("s2", "s2run"): mod = "v9mm_s2_" + p[4]  # V9-4 step 2: '<grp> <desc> s2run <arm> <f>'
    if mod == "v10_fuse" and len(p) > 3: mod = "v10f_" + p[2].split(":")[0]; desc = p[2].split(":")[1].split("+")[-1]
    if mod == "v12_tf" and len(p) > 3: mod = "v10f_single"; desc = p[2].split(":")[1]      # V12-T: one descriptor, cost of single
    if mod == "v10_mexp2" and len(p) > 3: mod = "v10m2_" + ("or" if p[3].startswith("or") else "s")
    if mod == "v10_mexp" and len(p) > 4 and p[3] == "run": mod = "v10mx_" + p[4]          # V10: '<grp> <desc> run <arm> <f>'
    base = re.split(r"[:]", ds)[0]; base = re.sub(r"-q\d+$", "", base)
    tag = MODULE_TAG.get(mod, mod)
    if tag == "E53" and desc in ("u1", "u1v1"): tag = "E53u"
    if tag == "V9F" and p[1] == "learn": tag = "V9FL"                         # V9-3: training + E53 on every fold
    if tag == "E53" and len(p) > 4 and p[4].startswith("cf"): tag = "E57"     # calibration-fraction runs: always full mode
    if tag == "E53" and ds in DS_SCALE: tag = "E53f"                           # G4 (V9-8): no E52 selection for the set -> E53 FULL mode
    if tag == "V91" and len(p) > 4 and p[4] in ("l1t", "l23"): tag = {"l1t": "V91T", "l23": "V91B"}[p[4]]   # V9-1 '<ds> <desc> <seed> <sub>'
    return tag, base, desc


class CostModel:
    def __init__(self, reg=REG, obs=OBS):
        self.t = collections.defaultdict(list); self.m = collections.defaultdict(list)
        self.mt = collections.defaultdict(list)              # per (experiment tag, base): memory differs by experiment
        if os.path.exists(reg):
            for l in open(reg):
                r = json.loads(l)
                if r.get("status") != "ok" or not isinstance(r.get("compute"), dict) or "minutes" not in r["compute"]: continue
                tag = r["run_id"].split("_")[1]; base = re.sub(r"-q\d+$", "", r["dataset"].split(":")[0])
                self.t[(tag, base)].append(float(r["compute"]["minutes"]))
        self.t_obs = collections.defaultdict(list)          # serial-equivalent minutes from observed.jsonl (ipar known)
        if os.path.exists(obs):
            for l in open(obs):
                o = json.loads(l); tag, base, _ = parse(o["cmd"])
                if o.get("rc") == 0:                                   # serial-equivalent minutes
                    f = GRID_FRACTION.get(tag, 0.0); ip = o.get("ipar", 1)
                    self.t_obs[(tag, base)].append(o["wall_min"] / ((1 - f) + f / ip))
                if o.get("peak_rss_gb"):
                    v = o["peak_rss_gb"] / (1 + EXTRA_PER_WORKER * (o.get("ipar", 1) - 1))
                    self.m[base].append(v); self.mt[(tag, base)].append(v)

    def minutes(self, cmd, ipar=1):
        tag, base, _ = parse(cmd)
        # 01/12 fix: registry 'minutes' are WALL minutes of runs that may have used HMMLOC_PAR workers (ipar not recorded),
        # so mixing them with serial-equivalent observations under-estimated parallel jobs (W1: Boreas planned 97 min,
        # ran 132-146 min). Observations (ipar known) win; registry minutes are only a fallback.
        src = lambda k: self.t_obs.get(k) or self.t.get(k)
        v = src((tag, base))
        if not v and tag in RELATIVE and src((RELATIVE[tag][0], base)):
            v = [x * RELATIVE[tag][1] for x in src((RELATIVE[tag][0], base))]
        if v: t1 = statistics.median(v)
        else:
            same = [x for (tg, _), xs in list(self.t_obs.items()) + list(self.t.items()) if tg == tag for x in xs]
            t1 = statistics.median(same) if same else 10.0
        f = GRID_FRACTION.get(tag, 0.0)
        return t1 * ((1 - f) + f / max(1, ipar)) * _ds_scale(cmd, 0)

    def mem_gb(self, cmd, ipar=1):
        tag, base, _ = parse(cmd)
        tt = RELATIVE[tag][0] if tag in RELATIVE and not self.mt.get((tag, base)) else tag
        if self.mt.get((tt, base)): m1 = max(self.mt[(tt, base)])           # measured for this experiment (E52 -> E38)
        else: m1 = max(self.m[base]) if self.m.get(base) else MEM_PRIOR_GB.get(base, MEM_DEFAULT_GB)
        if "seqvlad" in cmd and base.startswith("msls"): m1 = max(m1, 16.0)   # R15
        m1 *= {"E53": 1.3, "E53u": 1.6}.get(tag, 1.0)   # E53: + smoothing chunks; E53u: K similarity matrices (review 01/12)
        return m1 * (1 + EXTRA_PER_WORKER * (max(1, ipar) - 1)) * _ds_scale(cmd, 1)
