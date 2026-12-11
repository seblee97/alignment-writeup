#!/bin/bash
# Runs the given seeds one after another, skipping finished ones. Usage: run_all.sh 0 2 4 6 8
cd "$(dirname "$0")"
for s in "$@"; do
  [ -f ../data/seed$s.json ] || python3 run037.py $s 2>&1 | grep --line-buffered -v -i -E "warn|self.blocks" >> ../data/run.log
done
