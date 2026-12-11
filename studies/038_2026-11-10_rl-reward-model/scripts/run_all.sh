#!/bin/bash
# Phase B sweep for the given seeds, then (with RETAIN=1) the retention variant. Skips finished seeds.
cd "$(dirname "$0")"
for s in "$@"; do
  [ -f ../data/B_seed$s.json ] || python3 phaseB038.py $s 2>&1 | grep --line-buffered -v -i -E "warn|self.blocks" >> ../data/phaseB.log
done
