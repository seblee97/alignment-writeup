#!/bin/bash
cd "$(dirname "$0")"
for s in "$@"; do python3 -W ignore stage2_042.py $s rl lagrange_est lagrange_oracle 2>&1 | grep -v -i warn >> ../data/stage2_lagrange.log; done
