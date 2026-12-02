#!/bin/bash
# The Church's live path budget at 100,000 rays with the room modes on (the default bank) against off, as two variants of
# one process, measured interleaved (rounds of 8 updates), as docs/benchmarks/path-100k-pc-2026-11-30/run.sh: one gated job
# that holds the card alone (--alone), the card sampled before Unity starts and every 10 s during the run (card.sh).
# usage: run.sh JOB_JSON_WINDOWS_PATH   (a TakeBatch job of the Church speech walk, as there)
set -u
cd "$(git rev-parse --show-toplevel)"
here=docs/benchmarks/room-modes-default-2026-12-01; out=.context/room-modes-default; mkdir -p $out
export HEAVY_QUIET=1 ACOUSTIC_PATH_BUDGET="$1"
common="population=100000,maximum=100000,iterationCap=16,edgeSlice=4,denoise=1"
~/.agentworld/bin/heavy --gpu --alone -- bash -c "
  for i in 1 2 3 4 5 6 7 8 9 10; do echo baseline; $here/card.sh; sleep 1; done > $out/run.card 2>&1
  (while :; do $here/card.sh; sleep 10; done) >> $out/run.card 2>&1 & s=\$!
  ACOUSTIC_PATH_BUDGET_ROUNDS=15 ACOUSTIC_PATH_BUDGET_VARIANTS='off:$common,modes=0;on:$common,modes=1' nice -n 10 python3 -u tools/unity_tests.py run TakeChecks.MeasurePathLiveBudget > $out/run.log 2>&1
  e=\$?; kill \$s; $here/card.sh >> $out/run.card; echo \"exit \$e\" >> $out/run.log
  grep -h '^PATH_' \$(ls -td .context/unity-tests/* | head -1)/unity.log > $out/run.out"
