cd /home/claude/am/studies/043_2026-11-11_optimiser-kernel/scripts
while pgrep -f "stageD043.py eval dpo_sgd_s0" > /dev/null; do sleep 20; done
pkill -f "stageD043.py eval rl_sgd_s0"; pkill -f "data/stageD/run.sh"; sleep 2; pkill -f "stageD043.py eval rl_sgd_s0"
for a in "train rl_sgdclip_s0" "eval rl_sgdclip_s0"; do
  NT=2 python3 -W ignore stageD043.py $a > ../data/stageD/$(echo $a | tr ' ' '_').log 2>&1
  echo "$(date +%H:%M:%S) done $a" >> ../data/stageD/queue.log
done
