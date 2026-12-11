#!/bin/bash
# usage: kag.sh <account> <kaggle CLI args...>
# Reads the token of <account> from $SP/secrets/accounts.tsv (format: username<TAB>KAGGLE_API_TOKEN, chmod 600).
# Never print the token, never commit accounts.tsv. SP = the session scratchpad directory.
SP=${SP:?set SP to the session scratchpad}
u=$1; shift
t=$(awk -F'\t' -v u="$u" '$1==u{print $2}' "$SP/secrets/accounts.tsv")
[ -n "$t" ] || { echo "no token for $u" >&2; exit 2; }
KAGGLE_API_TOKEN="$t" exec timeout ${KAG_TIMEOUT:-120} kaggle "$@"
