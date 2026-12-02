#!/bin/bash
# Async compute and the sort cadence at 100,000 rays on the gaming PC, one variant per gated job that holds the card
# alone (--alone), 4 rounds of 30 updates each. The options (async, pipeline, sortEvery) exist only on branch
# agentworld/audio-async-code: check it out first.
# usage: run.sh JOB_JSON_WINDOWS_PATH   (variants: s sa p pa s2 s4)
set -u
cd "$(git rev-parse --show-toplevel)"
out=.context/async; mkdir -p $out
export HEAVY_QUIET=1 ACOUSTIC_PATH_BUDGET="$1" ACOUSTIC_PATH_BUDGET_ROUNDS=4 ACOUSTIC_PATH_BUDGET_PERROUND=30
B="population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1"
for v in "s:$B" "sa:$B,async=1" "p:$B,pipeline=1" "pa:$B,pipeline=1,async=1" "s2:$B,sortEvery=2" "s4:$B,sortEvery=4"; do
  n=${v%%:*}
  ACOUSTIC_PATH_BUDGET_VARIANTS="$v" ~/.agentworld/bin/heavy --alone bash -c "
    nice -n 10 python3 -u tools/unity_tests.py run TakeChecks.MeasurePathLiveBudget > $out/$n.log 2>&1
    e=\$?; echo \"exit \$e\" >> $out/$n.log
    grep -h '^PATH_' \$(ls -td .context/unity-tests/* | head -1)/unity.log > $out/$n.out"
done
