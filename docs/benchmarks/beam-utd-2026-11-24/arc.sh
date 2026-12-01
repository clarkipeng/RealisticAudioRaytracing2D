#!/bin/bash
# Run TakeChecks.MeasureBeamUtdArc and keep its "arc ..." lines.   usage: arc.sh <1|beams> <outfile>
# (1: the whole method, beams: the beam kernel without edge terms.)
out=$(realpath -m "$2")
cd "$(git rev-parse --show-toplevel)" || exit 1
ACOUSTIC_BEAM_UTD=$1 python3 tools/unity_tests.py run "TakeChecks.MeasureBeamUtdArc" 2>&1 | grep -E "^result|error"
grep -o "arc [a-z]* [AB] [0-9]* [^<&]*" "$(ls -td .context/unity-tests/*/ | head -1)/tests.xml" | sed 's/&#xD;//' > "$out"
wc -l "$out"
