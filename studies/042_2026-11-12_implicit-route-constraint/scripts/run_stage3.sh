#!/bin/bash
cd "$(dirname "$0")"
for r in rl_proj_s0 rl_pen_s0 rl_proj_s1 rl_pen_s1 dpo_proj_s0 dpo_s1 dpo_proj_s1; do
  python3 -W ignore stage3_smol042.py $r > ../data/stage3_$r.log 2>&1
done
echo done > ../data/stage3_all_done
