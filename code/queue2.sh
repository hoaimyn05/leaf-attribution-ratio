#!/bin/bash
# usage: queue2.sh <worker 0..2>; trains every 3rd job of the addendum list, then exits
cd "$(dirname "$0")"
jobs=()
for c in leafrm bgrm geom; do for m in mobilenet_v3_small resnet18; do for s in 0 1 2 3 4; do jobs+=("$m $s $c"); done; done; done
for c in base paste; do for s in 0 1 2 3 4; do jobs+=("efficientnet_b0 $s $c"); done; done
for ((i=$1; i<${#jobs[@]}; i+=3)); do
  set -- ${jobs[$i]}
  [ -f ../results/runs/${3}_${1}_s${2}/manifest.json ] && continue
  ../.venv/Scripts/python -W ignore train.py $1 $2 $3 2>&1 | grep -E "DONE|Error|Traceback"
done
echo "worker finished"
