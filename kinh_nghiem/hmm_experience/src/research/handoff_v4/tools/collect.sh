#!/bin/bash
# collect.sh <account> <slug>: pull a finished Kaggle CPU kernel and merge its runs into research/registry (idempotent).
# Needs SP (scratchpad), REPO (repo path), BRANCH (git branch to push). Uses kag.sh from the same folder ($SP/kag.sh).
SP=${SP:?}; REPO=${REPO:?}; BRANCH=${BRANCH:?}; a=$1; s=$2
[ -f $SP/cpu/out_$s/.merged ] && { echo "$s already merged"; exit 0; }
mkdir -p $SP/cpu/out_$s; KAG_TIMEOUT=900 $SP/kag.sh $a kernels output $a/$s -p $SP/cpu/out_$s >/dev/null 2>&1
python3 -c "import json;m=json.load(open('$SP/cpu/out_$s/cpu_manifest.json'));print('$s rc',m['rc'],round(m['wall_min'],1),'min')" 2>&1 | tail -1
cd $REPO && python3 research/merge_remote_runs.py $SP/cpu/out_$s $a/$s | tail -2 && touch $SP/cpu/out_$s/.merged
cd $REPO && git add -A research && git commit -q -m "Merge remote CPU run $s" && for i in 1 2 3 4; do git push -q origin $BRANCH && break; sleep $((2**i)); done
