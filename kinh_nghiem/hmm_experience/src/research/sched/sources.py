"""Kaggle data sources a CPU job needs (single source of truth for research/dispatch_e18_wave.py and research/sched).
A source string is what kaggle/cpu/build_cpu.py takes: comma-separated `owner/kernel` or `ds:owner/dataset=fb1+fb2`.
A PUBLIC kernel (D16: GPU kernels may be public) can be used directly as `owner/kernel` by any account; give the CPU
session `"after": ["owner/kernel"]` so the orchestrator pushes it only once that kernel is COMPLETE (C7).
Rule (tầng C2 of CHIEN_LUOC_CHIA_VIEC.md): CPU-only accounts can mount PUBLIC DATASETS but not another account's
private kernel outputs, so a job whose data exists only as acc21 kernel output is pinned to acc21."""
OWN = "acc21/dive-vpr-nb15a-dump,acc21/dive-vpr-nb15b-dump,acc21/dive-vpr-nb16a-msls,acc21/dive-vpr-nb16b-msls"
VDD = "ds:acc21/vpr-descriptor-dumps=" + "+".join(["dive-vpr-nb15a-dump", "dive-vpr-nb15b-dump", "dive-vpr-nb15c-dump",
                                                          "dive-vpr-nb15d-dump", "dive-vpr-nb16a-msls", "dive-vpr-nb16b-msls"])
EXTRA = "ds:acc21/hmm-featbank-extra=hmm-k01-nordseg+hmm-k02-4s-stopgo+hmm-k03-4s-scene2+hmm-k04-4s-scene3"
V4 = ("ds:acc21/hmm-featbank-v4=dive-vpr-nb15a-dump+dive-vpr-nb15b-dump+dive-vpr-nb15c-dump+dive-vpr-nb15d-dump+"
      "dive-vpr-nb16a-msls+dive-vpr-nb16b-msls+hmm-k02-4s-stopgo+hmm-k03-4s-scene2+hmm-k04-4s-scene3+hmm-k07-jist+"
      "hmm-k08-jist4s+hmm-k13-newds+hmm-k14-kitti")
# hmm-featbank-v4 version 2 (29/11, 341 files): native NetVLAD/CosPlace (A33), k13, k14, and SALAD (nb15a/b, nb16a/b) +
# JIST (k07, k08) -> since v2 NO job is pinned to acc21 any more. The CPU runner UNIONS sources per file, so
# V4 + VDD together give every descriptor of a feature-bank folder.
# G4 (V9-8, research/data/G4_NEW_DATA.md): public datasets of the 15 unused NCLT sessions (6 descriptors + meta + sensors) and
# their CaseNet dumps + the re-extracted map; mounted into their own folder nclt-g4-dump (data.G4_FB)
G4_NCLT = ("nclt-vpr-dump-g4a", "nclt-vpr-dump-g4b", "nclt-vpr-dump-g4c", "nclt-vpr-dump-g4d", "nclt-vpr-dump-g4e")
G4_CASENET = ("g4-casenet-nclt-a", "g4-casenet-nclt-b")
G4_MAP = "nclt-vpr-dump-g4map"   # lead 03/12: map 2012-01-08 re-extracted on the G4 setup (6 descriptors + casenet + meta)


# Multi-scale descriptors (04/12): megaloc518 / salad518 / megaloc224 = PUBLIC datasets hmm-featbank-ms-<part> (root dump/<desc>/
# <file>.npy, rows = the 322-px dumps), aliased onto the feature-bank folder of the dataset's 322-px megaloc dump (data.DUMP_OF);
# only the parts listed here are published. Sources = the dataset's megaloc sources (meta) + that dataset.
MS_DESCS = ("megaloc518", "salad518", "megaloc224")
MS_OWNER = "acc21"
MS_FB = {"brisbane": ("hmm-featbank-ms-newds", "hmm-k13-newds"), "rc": ("hmm-featbank-ms-rc", "dive-vpr-nb15c-dump"),
         "4s2": ("hmm-featbank-ms-4s2", "hmm-k03-4s-scene2"), "4s3": ("hmm-featbank-ms-4s3", "hmm-k04-4s-scene3"),
         "cmu": ("hmm-featbank-ms-cmu", "dive-vpr-nb15d-dump"),
         "nord": ("hmm-featbank-ms-nord", "dive-vpr-nb15c-dump"),
         "stlucia": ("hmm-featbank-ms-stlucia", "stlucia-vpr-dump"),
         "msls-cph": ("hmm-featbank-ms-msls-cph", "dive-vpr-nb16a-msls"),
         "kitti": ("hmm-featbank-ms-kitti", "hmm-k14-kitti"),
         "nclt": ("hmm-featbank-ms-nclt", "nclt-vpr-dump"),
         "qut-gp": ("hmm-featbank-ms-qut", "hmm-k13-newds"), "qut-sb": ("hmm-featbank-ms-qut", "hmm-k13-newds"),
         "4s": ("hmm-featbank-ms-4s1", "hmm-k02-4s-stopgo"),
         "msls-sf": ("hmm-featbank-ms-msls-sf", "dive-vpr-nb16b-msls"),
         "boreas": [("hmm-featbank-ms-boreasg3n", "boreas-vpr-dump"), ("hmm-featbank-ms-boreasg3ab", "boreas-vpr-dump"),
                    ("hmm-featbank-ms-boreas8a", "boreas-vpr-dump"), ("hmm-featbank-ms-boreas8b", "boreas-vpr-dump")],
         "oxford": ("hmm-featbank-ms-oxford", "oxford-robotcar-vpr-dump")}   # oxford sources = 320x224 images_small     # base dataset -> (Kaggle dataset slug, feature-bank folder)

# BoQ (Ali-bey CVPR'24, DINOv2 + BoQ 12288-d, 322x322, weights mirror acc21/boq-weights): desc "boq", PUBLIC datasets
# hmm-featbank-boq-<part> with the same layout / aliasing as MS_FB.
BOQ_FB = {"brisbane": ("hmm-featbank-boq-newds", "hmm-k13-newds"), "qut-gp": ("hmm-featbank-boq-newds", "hmm-k13-newds"),
          "qut-sb": ("hmm-featbank-boq-newds", "hmm-k13-newds"),
         "kitti": ("hmm-featbank-boq-kitti", "hmm-k14-kitti"),
         "rc": ("hmm-featbank-boq-rc", "dive-vpr-nb15c-dump"),
         "stlucia": ("hmm-featbank-boq-stlucia", "stlucia-vpr-dump"),
         "4s": ("hmm-featbank-boq-4s1", "hmm-k02-4s-stopgo"),
         "4s2": ("hmm-featbank-boq-4s2", "hmm-k03-4s-scene2"),
         "4s3": ("hmm-featbank-boq-4s3", "hmm-k04-4s-scene3"),
         "cmu": ("hmm-featbank-boq-cmu", "dive-vpr-nb15d-dump"),
         "nord": ("hmm-featbank-boq-nord", "dive-vpr-nb15c-dump"),
         "msls-cph": ("hmm-featbank-boq-msls-cph", "dive-vpr-nb16a-msls"),
         "msls-sf": ("hmm-featbank-boq-msls-sf", "dive-vpr-nb16b-msls"),
         "nclt": ("hmm-featbank-boq-nclt", "nclt-vpr-dump"),
         "oxford": ("hmm-featbank-boq-oxford", "oxford-robotcar-vpr-dump")}


def sources_for(ds, desc):
    """-> (source string or None if the job is local-only, pinned account or None)."""
    base = ds.split(":")[0].replace("-tw", "").split("-q")[0]
    if desc in MS_DESCS or desc == "boq":
        tab = BOQ_FB if desc == "boq" else MS_FB
        if base not in tab or ds == "nclt:g4": return None, None      # nclt:g4 = re-extracted G4 folder, no MS dump
        ents = tab[base]; ents = [ents] if isinstance(ents[0], str) else ents     # one (slug, folder) or a list of them
        return sources_for(ds, "megaloc")[0] + "".join(f",ds:{MS_OWNER}/{slug}={fb}" for slug, fb in ents), None
    if ds == "nclt:g4":                                 # PROTOCOL v8 G4 (V9-8): RE-EXTRACTED map 2012-01-08 (g4map) + the 15 G4 sessions,
        # all in their own folder nclt-g4-dump (data.G4_FB); the old nclt-vpr-dump / g2-casenet-nclt are NOT mounted there
        b = ",".join(f"ds:acc21/{x}=nclt-g4-dump" for x in G4_NCLT + (G4_MAP,))
        if desc == "casenet": b += "," + ",".join(f"ds:acc21/{x}=nclt-g4-dump" for x in G4_CASENET)
        return b, None
    if desc == "casenet" and not ds.startswith(("boreas:g", "boreas:all")):   # V9-4: boreas:all = every part; G2 (02/12): private CaseNet dumps on acc11, mounted next to the base parts
        cn = {"nord": "nb15c=dive-vpr-nb15c-dump", "rc": "nb15c=dive-vpr-nb15c-dump", "cmu": "nb15c=dive-vpr-nb15c-dump",
              "nordseg1": "k01-nordseg=hmm-k01-nordseg", "4s": "k02-4s=hmm-k02-4s-stopgo", "4s2": "k03-4s2=hmm-k03-4s-scene2",
              "4s3": "k04-4s3=hmm-k04-4s-scene3", "qut-gp": "k13-newds=hmm-k13-newds", "qut-sb": "k13-newds=hmm-k13-newds",
              "brisbane": "k13-newds=hmm-k13-newds", "kitti": "k14-kitti=hmm-k14-kitti", "stlucia": "stlucia=stlucia-vpr-dump",
              "nclt": "nclt=nclt-vpr-dump", "boreas": "boreas=boreas-vpr-dump"}[base]
        return sources_for(ds, "netvlad")[0] + f",ds:acc11/g2-casenet-{cn}", None   # public since 02/12 (A75/D37)
    if desc == "jist":
        return V4, None
    if desc.startswith("seqvlad"):
        return "ds:acc21/hmm-seqvlad-frames=hmm-k12-seqvlad," + VDD, None
    if desc.endswith("_nat") or base in ("brisbane", "qut-gp", "qut-sb", "kitti"):
        extra = [VDD] if base in ("nord", "rc", "cmu", "msls-cph", "msls-sf") else ([EXTRA] if base in ("4s", "4s2", "4s3") else [])
        return ",".join([V4] + extra), None                       # native dumps (+ meta) and k13/k14 live in hmm-featbank-v4
    if base in ("nord", "msls-cph", "msls-sf") and desc == "salad":
        return V4 + "," + VDD, None
    if base in ("nord", "rc", "cmu", "msls-cph", "msls-sf"):
        return VDD, None
    if base.startswith("nordseg") or base in ("4s", "4s2", "4s3"):
        return EXTRA, None
    if ds.split(":")[0] == "boreas" and ds.split(":")[-1] in ("g3p", "g3n", "g3a", "g3b", "all"):   # PROTOCOL v7 (G3) + V9-4 boreas:all: every Boreas part
        b = ",".join(f"ds:acc21/{x}=boreas-vpr-dump" for x in ("boreas-vpr-dump", "boreas-vpr-dump-v6", "boreas-vpr-dump-v7a",
                                                                     "boreas-vpr-dump-v7b", "boreas-vpr-dump-v7c"))
        if desc == "casenet":
            b += "," + ",".join(f"ds:acc11/{x}=boreas-vpr-dump" for x in ("g2-casenet-boreas", "g2-casenet-boreas-v6",
                                                                           "g3-casenet-boreas-v7a", "g3-casenet-boreas-v7bc"))
        return b, None
    if ds.startswith("boreas:g1"):                     # PROTOCOL v6: new 2024-25 sequences live in boreas-vpr-dump-v6 (same folder)
        cn = ",ds:acc11/g2-casenet-boreas=boreas-vpr-dump,ds:acc11/g2-casenet-boreas-v6=boreas-vpr-dump" if desc == "casenet" else ""
        return "ds:acc21/boreas-vpr-dump=boreas-vpr-dump,ds:acc21/boreas-vpr-dump-v6=boreas-vpr-dump" + cn, None
    if base in ("oxford", "nclt", "stlucia", "boreas"):
        slug = {"oxford": "oxford-robotcar-vpr-dump"}.get(base, f"{base}-vpr-dump")
        return f"ds:acc21/{slug}={slug}", None
    return None, None


U1_STD = ["netvlad", "cosplace", "mixvpr", "salad", "megaloc", "dinov2"]
NUSC = "ds:acc21/hmm-k15-nusc=hmm-k15-nusc"          # W6b: public dataset of the G1 extraction (meta + 6 descriptors)


def sources_e53(ds, desc):
    """E53 jobs: 'u1' needs every standard descriptor of the dataset (union of the single-descriptor sources); nusc the G1 dump."""
    if ds.split(":")[0] == "nusc": return NUSC
    if desc not in ("u1", "u1v1"): return sources_for(ds, desc)[0]          # u1v1 = E56 (U1 + V1), same data as u1
    parts = []
    for d in U1_STD:
        for p in (sources_for(ds, d)[0] or "").split(","):
            if p and p not in parts: parts.append(p)
    return ",".join(parts)


def _cell(cmd):
    """(dataset, descriptor) of a job; e41_regime takes '<out.json> <ds:desc[:seed]>' (one cell per job in W3)."""
    p = cmd.split()
    if p[0].endswith("e41_regime"):
        ds, desc = p[2].split(":")[:2]; return ds, desc
    return (p[1], p[2]) if len(p) > 2 else (None, None)


def sources(cmd):
    p = cmd.split()
    if p[0].split(".")[-1] == "r3_synth": return ""         # R3 synthetic: pure numpy, no data source
    if p[0].endswith("w7_pilots"):                     # "<module> x1|c3 <ds> <desc> [<desc2>]": union of the descriptors' sources
        parts = []
        for d in p[3:]:
            for x in (sources_for(p[2], d)[0] or "").split(","):
                if x and x not in parts: parts.append(x)
        return ",".join(parts)
    if p[0].endswith("e54_t3"):                        # "<module> <ds> <d1> <d2> [seed]": union of both descriptors' sources
        parts = []
        for d in (p[2], p[3]):
            for x in (sources_for(p[1], d)[0] or "").split(","):
                if x and x not in parts: parts.append(x)
        return ",".join(parts)
    if p[0].endswith("w7_x2"):                         # X2 'all': every P3 universe cell (16 datasets x {netvlad, salad})
        from hmmloc.exp.w7_x2 import UNIVERSE_DS
        parts = []
        for ds in UNIVERSE_DS:
            for d in ("netvlad", "salad"):
                for x in (sources_for(ds, d)[0] or "").split(","):
                    if x and x not in parts: parts.append(x)
        return ",".join(parts)
    if p[0].endswith("b13_mpf"):                       # "<module> <ds> <seed> d1,d2,...": union of the descriptors' sources
        parts = []
        for d in p[3].split(","):
            for x in (sources_for(p[1], d)[0] or "").split(","):
                if x and x not in parts: parts.append(x)
        return ",".join(parts)
    if p[0].split(".")[-1] in ("v8_diag", "v8_metric", "v8_p7") and len(p) >= 4:   # V8 pilots: "<module> <sub> <ds> <desc>"
        return sources_for(p[2], p[3])[0]
    if p[0].split(".")[-1] == "v9_hgate_frames" and len(p) >= 3:   # V9-5: the cell's feature bank + the public P10 bundle
        return sources_for(p[1], p[2])[0] + ",ds:acc29/v9-hgate-bundle=v9hgate"
    if p[0].split(".")[-1] == "v9_mech" and len(p) >= 4:   # V9-6: "<module> cell <ds> <desc> <seed>" (E53 episodes, u1 incl.)
        return sources_e53(p[2], p[3])
    if p[0].split(".")[-1] == "v9_fil" and len(p) >= 4:   # V9-3: "<module> base|selftest|learn <ds> <desc> [k]"; learn reads every dev dataset (LODO sources)
        if not p[1].startswith("learn"): return sources_for(p[2], p[3])[0]
        from research.pilots.v9_fil import DATASETS, has
        parts = []
        for ds_ in DATASETS:
            for x in ((sources_for(ds_, p[3])[0] or "") if has(ds_, p[3]) else "").split(","):
                if x and x not in parts: parts.append(x)
        return ",".join(parts)
    if p[0].split(".")[-1] in ("v10_fuse", "v12_tf") and len(p) >= 3:   # V10-C: "<module> <ds> <kind>:<d1>[+<d2>] <fold>": union of the descriptors' sources
        parts = []
        for d in p[2].split(":")[1].split("+"):
            for x in (sources_for(p[1], d)[0] or "").split(","):
                if x and x not in parts: parts.append(x)
        return ",".join(parts)
    ds, desc = _cell(cmd)
    if ds and cmd.split()[0].endswith("e53_v4"): return sources_e53(ds, desc)
    return sources_for(ds, desc)[0] if ds else None


def pinned_account(cmd):
    p = cmd.split()
    if p[0].split(".")[-1] in ("v8_diag", "v8_metric", "v8_p7") and len(p) >= 4: return sources_for(p[2], p[3])[1]
    ds, desc = _cell(cmd)
    return sources_for(ds, desc)[1] if ds else None
