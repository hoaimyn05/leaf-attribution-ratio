#!/bin/bash
# runs attribution for each run as soon as its training manifest exists
cd "$(dirname "$0")"
for c in base paste; do for m in mobilenet_v3_small resnet18; do for s in 0 1 2 3 4; do
  d=../results/runs/${c}_${m}_s${s}
  until [ -f $d/manifest.json ]; do sleep 20; done
  [ -f $d/per_image.csv ] || ../.venv/Scripts/python -W ignore run_attrib.py $m $s $c 2>&1 | grep DONE
done; done; done
echo finished
