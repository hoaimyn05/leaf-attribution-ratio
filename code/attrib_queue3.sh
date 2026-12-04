#!/bin/bash
# EfficientNet attribution, started once GPU memory frees up; progress is logged
cd "$(dirname "$0")"
until [ $(cat ../results/train2_log*.txt | grep -c DONE) -ge 38 ]; do sleep 30; done
echo "start $(date)"
for c in base paste; do for s in 0 1 2 3 4; do
  d=../results/runs/${c}_efficientnet_b0_s${s}
  until [ -f $d/manifest.json ]; do sleep 20; done
  [ -f $d/per_image.csv ] || ../.venv/Scripts/python -W ignore run_attrib.py efficientnet_b0 $s $c 2>&1 | grep -E --line-buffered "DONE|Error|Traceback|/220 "
done; done
../.venv/Scripts/python -W ignore eval_ablate.py efficientnet_b0 2>&1 | tail -1
echo finished
