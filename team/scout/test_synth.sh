#!/bin/bash
# Synthetic test for scout_pos.py. Usage: PY=<python with spacy+en_core_web_sm+pandas+pyyaml> ./test_synth.sh [easy|hard]
set -e; HERE=$(cd "$(dirname "$0")" && pwd); LIN=${LINEAGE_SRC:-$HOME/genealogy-hq/lineage-tarball-1014/src}
T=$(mktemp -d); mkdir -p $T/src $T/data/teacher_outputs $T/data/student_outputs
cp "$LIN/common.py" "$HERE/scout_pos.py" $T/src/
M=$HERE/make_synth.py; [ "$1" = hard ] && M=$HERE/make_synth_hard.py
${PY:-python3} $M $T && cd $T/src && ${PY:-python3} scout_pos.py; echo "fixture: $T"
