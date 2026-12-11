#!/bin/bash
cd /home/claude/pilot039
for r in ul_s0 sft_s0 dpo_s0 rl_s0 ulanch_s0 ul_s1 rl_s1; do
  /home/claude/env039/bin/python stages.py train $r >> out/log_$r.txt 2>&1
  /home/claude/env039/bin/python stages.py eval $r >> out/log_$r.txt 2>&1
  find out/$r -name "resume.pt" -delete
done
echo ALLDONE >> out/queue_done.txt
