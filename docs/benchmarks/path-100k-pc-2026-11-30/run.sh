#!/bin/bash
# The Church's live path budget at 100,000 rays on the gaming PC, one variant per gated job that holds the card
# alone (--alone). card.sh samples the card for 10 s before Unity starts (the baseline: what everything else on the
# card uses) and every 10 s during the run. A run counts when no process but this Unity and idle clients (Steam)
# appears, and the baseline's card utilisation stays near zero.
# usage: run.sh JOB_JSON_WINDOWS_PATH [NAME...]   (names: c100 c23k auto6; default all three)
# JOB_JSON is a TakeBatch job of the Church speech walk with "shader": "Assets/Resources/Acoustics/PathMethod.compute".
set -u
cd "$(git rev-parse --show-toplevel)"
here=docs/benchmarks/path-100k-pc-2026-11-30; out=.context/path-100k; mkdir -p $out
export HEAVY_QUIET=1 ACOUSTIC_PATH_BUDGET="$1"; shift
want=" ${*:-c100 c23k auto6} "
for v in "c100:population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1" \
         "c23k:population=23000,iterationCap=16,edgeSlice=4,denoise=1" \
         "auto6:budget=6,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1"; do
  n=${v%%:*}; [[ $want == *" $n "* ]] || continue; r=15; [ $n = auto6 ] && r=40
  ~/.agentworld/bin/gpu --alone bash -c "
    for i in 1 2 3 4 5 6 7 8 9 10; do echo baseline; $here/card.sh; sleep 1; done > $out/$n.card 2>&1
    (while :; do $here/card.sh; sleep 10; done) >> $out/$n.card 2>&1 & s=\$!
    ACOUSTIC_PATH_BUDGET_ROUNDS=$r ACOUSTIC_PATH_BUDGET_VARIANTS='$v' nice -n 10 python3 -u tools/unity_tests.py run TakeChecks.MeasurePathLiveBudget > $out/$n.log 2>&1
    e=\$?; kill \$s; $here/card.sh >> $out/$n.card; echo \"exit \$e\" >> $out/$n.log
    grep -h '^PATH_' \$(ls -td .context/unity-tests/* | head -1)/unity.log > $out/$n.out"
done
