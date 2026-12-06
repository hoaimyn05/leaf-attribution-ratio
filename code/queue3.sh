#!/bin/bash
# protocol C, P11 training: worker <w> of 2
cd "$(dirname "$0")"
w=$1; n=0
for c in shapepaste cutmix; do for m in mobilenet_v3_small resnet18; do for s in 0 1 2 3 4; do
  if [ $((n % 2)) -eq $w ]; then
    [ -f ../results/runs/${c}_${m}_s${s}/manifest.json ] || ../.venv/Scripts/python -W ignore train.py $m $s $c 2>&1 | grep -E --line-buffered "DONE|Error|Traceback"
  fi
  n=$((n+1))
done; done; done
echo "worker finished"
