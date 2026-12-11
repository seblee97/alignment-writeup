#!/bin/bash
# second worker: same runs, seeds in reverse order; lock files prevent duplicates
cd "$(dirname "$0")"
for s in 4 3 2 1 0; do
  while [ ! -f ../data/pred/pred_harm_seed$s.json ]; do sleep 20; done
  for o in dpo sft ul; do NT=1 python -W ignore train045.py $s $o; done
done
