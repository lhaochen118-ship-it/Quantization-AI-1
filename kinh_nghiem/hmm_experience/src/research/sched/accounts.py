"""Kaggle account policy (user decisions 29/11/2026, DECISIONS D16; research/reports/CHIEN_LUOC_CHIA_VIEC.md C5).
- CPU commit sessions: allowed on EVERY account the user has granted (tokens in $SP/secrets/accounts.tsv; the user adds
  accounts on request), used in PRIORITY order, and only as many as the plan needs (parsimony: no spreading "just because").
- GPU: every granted account, 2 sessions each (D29, 01/12; D13 superseded). D28: choose the faster option."""
import os

PRIORITY = ["acc21", "acc30", "acc26", "acc14", "acc15", "acc11"]      # user order, 29/11
GPU_ACCOUNTS = ["acc21", "acc30", "acc26", "acc14", "acc15", "acc11", "acc24", "acc25",
                "acc18", "acc01", "acc22", "acc20", "acc23", "acc28", "acc13",
                "acc12", "acc16", "acc07", "acc27", "acc04", "acc19", "acc08", "acc17",
                "acc06", "acc05", "acc09", "acc10", "acc02", "acc03"]     # 04/12: +10 accounts granted; D29 (01/12): ALL 19 accounts, 2 GPU (L4x4) sessions each; D16 order
KNOWN = ["acc21", "acc24", "acc25", "acc18", "acc30", "acc26", "acc01",
         "acc14", "acc29", "acc22", "acc15", "acc11", "acc20", "acc23", "acc28",
         "acc13", "acc12", "acc16", "acc07", "acc27"]                                              # granted by 29/11


def granted(tsv=None):
    """Accounts with a token (names only; the token column is never read here)."""
    tsv = tsv or os.path.join(os.environ.get("SP", ""), "secrets", "accounts.tsv")
    if os.path.exists(tsv):
        return [l.split("\t", 1)[0].strip() for l in open(tsv) if l.strip()]
    return list(KNOWN)


def cpu_priority(tsv=None):
    """All granted accounts, user priority first, the rest in the order they were granted."""
    g = granted(tsv)
    return [a for a in PRIORITY if a in g] + [a for a in g if a not in PRIORITY]
