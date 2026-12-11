#!/bin/bash
cd "$(dirname "$0")"
python3 -W ignore stage2_042.py 4 rl unconstrained proj_est proj_oracle proj_shuffled penalty rm_ladder lagrange_est lagrange_oracle 2>&1 | grep -v -i warn >> ../data/stage2.log
