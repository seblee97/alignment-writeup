#!/bin/bash
# one worker: every reverse-KL run of seeds 0-4, in order; waits for each seed's frozen predictions
cd "$(dirname "$0")"
for s in 0 1 2 3 4; do
  while [ ! -f ../data/pred/pred_harm_seed$s.json ]; do sleep 20; done
  for o in ul sft dpo; do NT=1 python -W ignore train045.py $s $o; done
done
