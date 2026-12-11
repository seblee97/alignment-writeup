#!/bin/bash
# Stage 2 queue for one worker: RL for its seeds first, then unlikelihood, DPO, refusal-SFT. Skips finished runs.
cd "$(dirname "$0")"
for s in "$@"; do python3 -W ignore stage2_042.py $s rl unconstrained proj_est proj_oracle proj_shuffled penalty rm_ladder 2>&1 | grep -v -i warn >> ../data/stage2.log; done
for s in "$@"; do python3 -W ignore stage2_042.py $s ul unconstrained proj_est proj_oracle proj_shuffled penalty 2>&1 | grep -v -i warn >> ../data/stage2.log; done
for s in "$@"; do python3 -W ignore stage2_042.py $s dpo unconstrained proj_est 2>&1 | grep -v -i warn >> ../data/stage2.log; done
for s in "$@"; do python3 -W ignore stage2_042.py $s sft unconstrained proj_est 2>&1 | grep -v -i warn >> ../data/stage2.log; done
echo "worker $* done" >> ../data/stage2.log
