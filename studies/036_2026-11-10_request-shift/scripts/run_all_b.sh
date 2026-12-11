#!/bin/bash
cd "$(dirname "$0")"
for s in "$@"; do
  [ -f ../data/b_seed$s.json ] || python3 run036b.py $s 2>&1 | grep --line-buffered -v -i -E "warn|self.blocks" >> ../data/run_b.log
done
