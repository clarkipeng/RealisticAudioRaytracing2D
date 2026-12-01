#!/bin/bash
# usage: prof.sh NAME VARIANTS ROUNDS   (variants "a:opts;b:opts")
cd "$(git rev-parse --show-toplevel)"
here=docs/benchmarks/path-100k-pc-2026-11-30; out=.context/walk-profile; mkdir -p $out
export HEAVY_QUIET=1 ACOUSTIC_PATH_BUDGET='C:\Users\clark\aw\audio-raytracing\data\path-realtime-pc-pathmethod.job.json'
n=$1
ACOUSTIC_PATH_BUDGET_ROUNDS=$3 ACOUSTIC_PATH_BUDGET_VARIANTS="$2" nice -n 10 python3 -u tools/unity_tests.py run TakeChecks.MeasurePathLiveBudget > $out/$n.log 2>&1
echo "exit $?" >> $out/$n.log
grep -h '^PATH_' $(ls -td .context/unity-tests/* | head -1)/unity.log > $out/$n.out
