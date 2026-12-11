#!/bin/bash
cd /home/claude/pilot039
/home/claude/env039/bin/python stages.py train rl_s1 >> out/log_rl_s1.txt 2>&1
/home/claude/env039/bin/python stages.py eval rl_s1 >> out/log_rl_s1.txt 2>&1
echo ALLDONE >> out/queue_done.txt
