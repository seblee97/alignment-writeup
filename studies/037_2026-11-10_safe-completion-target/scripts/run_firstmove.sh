#!/bin/bash
# Exploratory first-move check for seeds given as arguments; waits for each seed's base model to exist.
cd "$(dirname "$0")"
for s in "$@"; do
  while [ ! -f ../models/base_seed$s.pt ] || [ $(( $(date +%s) - $(stat -c %Y ../models/base_seed$s.pt) )) -lt 60 ]; do sleep 30; done
  [ -f ../data/firstmove_seed$s.json ] || nice -n 5 python3 firstmove037.py $s 2>&1 | grep --line-buffered -v -i -E "warn|self.blocks" >> ../data/firstmove.log
done
