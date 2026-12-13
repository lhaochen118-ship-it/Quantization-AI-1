"""CSGC-KV (Branch A, V0.4): calibrated-grid selective causal V-code correction.

Provenance (read-only reuse of tracks/akv/code, never modified):
  quant.py, attn.py, stats.py   byte-identical copies of tracks/akv/code/akv/{quant,attn,stats}.py
  bs_fallback.py                byte-identical copy of ops/shared/bs_fallback.py
  codec.py                      adapted from tracks/akv/code/akv/stream.py (_clip, seal_block, blocks_for) and
                                solver.py (coord_descent -> budgeted greedy, |dz|<=1, acceptance/fallback added)
  model_io.py                   adapted from tracks/akv/code/akv/model_io.py (attention hook, capture), batch>1 support
SHA256 of the sources and copies: state/evidence/A0-01/code_provenance.json.
"""
CANDIDATE = "csgc-v1"
