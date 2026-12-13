#!/bin/bash
# Start the qtri orchestrator. Tokens ONLY via env QTRI_ACC (never written to disk). Refuses 0 accounts (QL-A57).
# Run as a background task of the agent session: the process exits (re-invoking the agent) only when a decision is needed.
set -u
[ -z "${QTRI_ACC:-}" ] && { echo "QTRI_ACC empty: refuse (QL-A57)"; exit 2; }
cd "$(dirname "$0")/.."
if pgrep -f "ops/qtri.py loop" >/dev/null; then echo "already running (pid $(pgrep -f 'ops/qtri.py loop'))"; exit 0; fi
export QTRI_WORK="${QTRI_WORK:-/tmp/qtri_work}"
export QTRI_NO_RTX="${QTRI_NO_RTX:-}"
export QTRI_T4_ONLY="${QTRI_T4_ONLY-}"         # k11: T4 x2 only (owner, 2026-12-11); re-test RTX at 21:00 UTC
export QTRI_RETIRE="${QTRI_RETIRE:-k01 k02}"   # owner 2026-12-12: finish running jobs, no new pushes
export QTRI_FORCE="${QTRI_FORCE:-AKV/K03_L AKV/K17_Q CDQ/E09_Q! CDQ/E09_L!}"   # owner 2026-12-13: K03_L (L family, frozen candidate, no rescue), K17_Q diag, CDQ E09 descriptive despite E08 FAIL
export QTRI_QUIET="${QTRI_QUIET:-nocode-,rules-,nogpu-}"  # informational attention keys that must not trigger an exit
exec python3 -u ops/qtri.py loop
