#!/bin/bash
cd "$(dirname "$0")"
for c in base paste; do for s in 0 1 2 3 4; do
  d=../results/runs/${c}_efficientnet_b0_s${s}
  until [ -f $d/manifest.json ]; do sleep 20; done
  [ -f $d/per_image.csv ] || ../.venv/Scripts/python -W ignore run_attrib.py efficientnet_b0 $s $c 2>&1 | grep -E "DONE|Error|Traceback"
done; done
../.venv/Scripts/python -W ignore eval_ablate.py efficientnet_b0 2>&1 | tail -1
echo finished
