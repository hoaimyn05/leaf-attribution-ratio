#!/bin/bash
# P10: probe the 15 locked baseline runs on the FieldPlant set, one at a time (shared GPU).
cd "$(dirname "$0")"
for m in mobilenet_v3_small resnet18 efficientnet_b0; do
  for s in 0 1 2 3 4; do
    f=../results/runs/base_${m}_s${s}/probe_ext.csv
    [ -f "$f" ] && { echo "skip $m s$s"; continue; }
    ../.venv/Scripts/python -W ignore probe_ext.py $m $s 2>&1 | grep -E --line-buffered "DONE|Error|Trace|error"
  done
done
echo ext-done
