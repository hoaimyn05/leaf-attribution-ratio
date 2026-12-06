#!/bin/bash
# protocol C confirmation chain: light probes now, heavy jobs after P11 training
cd "$(dirname "$0")"
echo $$ > ../results/chainC.pid
./probe_queue.sh test paste mobilenet_v3_small resnet18
until [ $(ls ../results/runs/{shapepaste,cutmix}_*/manifest.json 2>/dev/null | wc -l) -ge 20 ]; do sleep 30; done
./probe_queue.sh test base efficientnet_b0
./probe_queue.sh test shapepaste mobilenet_v3_small resnet18
./probe_queue.sh test cutmix mobilenet_v3_small resnet18
for m in mobilenet_v3_small resnet18; do
  [ -f ../results/runs/base_${m}_s0/roadsens.csv ] || ../.venv/Scripts/python -W ignore roadsens.py $m 2>&1 | grep -E --line-buffered "DONE|Error|Traceback"
done
echo "chain finished"
