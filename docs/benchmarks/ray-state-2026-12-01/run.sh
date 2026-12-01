#!/bin/bash
# The Church's live path budget at 100,000 and 23,000 rays on the gaming PC, one variant per gated job that holds the
# card alone (--alone), counted under the rule of path-100k-pc-2026-11-30 (card.sh samples the card before and during).
# usage: run.sh JOB_JSON_WINDOWS_PATH TAG [NAME...]   (names: c100 c23k c100stages; default c100 c23k)
# TAG names the output folder .context/ray-state/TAG, so the baseline and the packed state each get theirs.
set -u
cd "$(git rev-parse --show-toplevel)"
here=docs/benchmarks/path-100k-pc-2026-11-30; out=.context/ray-state/$2; mkdir -p $out
export HEAVY_QUIET=1 ACOUSTIC_PATH_BUDGET="$1"; shift 2
want=" ${*:-c100 c23k} "
for v in "c100:population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1" \
         "c23k:population=23000,iterationCap=16,edgeSlice=4,denoise=1" \
         "c100stages:population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1,stages=1"; do
  n=${v%%:*}; [[ $want == *" $n "* ]] || continue; r=15
  ~/.agentworld/bin/gpu --alone bash -c "
    for i in 1 2 3 4 5 6 7 8 9 10; do echo baseline; $here/card.sh; sleep 1; done > $out/$n.card 2>&1
    (while :; do $here/card.sh; sleep 10; done) >> $out/$n.card 2>&1 & s=\$!
    ACOUSTIC_PATH_BUDGET_ROUNDS=$r ACOUSTIC_PATH_BUDGET_VARIANTS='$v' nice -n 10 python3 -u tools/unity_tests.py run TakeChecks.MeasurePathLiveBudget > $out/$n.log 2>&1
    e=\$?; kill \$s; $here/card.sh >> $out/$n.card; echo \"exit \$e\" >> $out/$n.log
    grep -h '^PATH_' \$(ls -td .context/unity-tests/* | head -1)/unity.log > $out/$n.out"
done
