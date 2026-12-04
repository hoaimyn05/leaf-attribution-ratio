#!/bin/bash
# usage: probe_queue.sh <split> <cond> [models...]
cd "$(dirname "$0")"
split=$1; cond=$2; shift 2
models=${@:-"mobilenet_v3_small resnet18 efficientnet_b0"}
for m in $models; do for s in 0 1 2 3 4; do
  d=../results/runs/${cond}_${m}_s${s}
  [ -f $d/best.pt ] || { echo "MISSING $d"; continue; }
  [ -f $d/probe_${split}.csv ] || ../.venv/Scripts/python -W ignore probe.py $m $s $cond $split 2>&1 | grep -E --line-buffered "DONE|Error|Traceback"
done; done
echo finished
