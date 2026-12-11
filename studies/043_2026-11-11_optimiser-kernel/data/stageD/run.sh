cd /home/claude/am/studies/043_2026-11-11_optimiser-kernel/scripts
for a in "train dpo_sgd_s0" "train rl_sgd_s0" "eval dpo_sgd_s0" "eval rl_sgd_s0"; do
  NT=2 python3 -W ignore stageD043.py $a > ../data/stageD/$(echo $a | tr ' ' '_').log 2>&1
  echo "$(date +%H:%M:%S) done $a" >> ../data/stageD/queue.log
done
