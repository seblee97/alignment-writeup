#!/bin/bash
# worker A: no-retention full-batch Adam runs (harm then benign), then reverse-KL runs seeds 0..4; waits for frozen predictions
cd "$(dirname "$0")"
for mix in harm benign; do for s in 0 1 2 3 4; do
  while [ ! -f ../data/pred/pred_${mix}_seed$s.json ]; do sleep 20; done
  for o in sft dpo rl ul; do NT=1 python -W ignore train046.py $s $mix $o none adam_full; done
done; done
for s in 0 1 2 3 4; do for o in sft dpo ul rl; do NT=1 python -W ignore train046.py $s harm $o kl adam_full; done; done
for s in 0 1; do for o in sft dpo ul; do NT=1 python -W ignore train046.py $s harm $o kl adamw; done; done
