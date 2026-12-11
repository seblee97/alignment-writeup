#!/bin/bash
# Usage: run_queue.sh JOBFILE. Runs the jobs of JOBFILE one after another (one thread); logs to data/logs/.
cd "$(dirname "$0")"; mkdir -p ../data/logs
while read -r j; do
  [ -z "$j" ] && continue
  n=$(echo $j | tr " " "_" | sed "s/.py//")
  NT=${NT:-1} python3 -W ignore $j > ../data/logs/$n.log 2>&1
  echo "$(date +%H:%M:%S) done($?) $j" >> ../data/logs/queue.log
done < "$1"
