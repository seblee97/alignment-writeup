#!/bin/bash
# worker B: reverse-KL full-batch Adam runs in reverse seed order, then the AdamW check; lock files prevent duplicates
cd "$(dirname "$0")"
for s in 4 3 2 1 0; do
  while [ ! -f ../data/pred/pred_harm_seed$s.json ]; do sleep 20; done
  for o in rl ul dpo sft; do NT=1 python -W ignore train046.py $s harm $o kl adam_full; done
done
for s in 1 0; do for o in ul dpo sft; do NT=1 python -W ignore train046.py $s harm $o kl adamw; done; done
