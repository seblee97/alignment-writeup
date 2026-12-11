#!/bin/bash
cd "$(dirname "$0")"
w=$1; shift
for s in "$@"; do [ -f ../data/stage1_${w}_seed$s.json ] || python3 -W ignore stage1_042.py $s $w 2>&1 | grep -v -i warn >> ../data/stage1_$w.log; done
