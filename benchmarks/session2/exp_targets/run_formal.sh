#!/bin/bash
# exp_targets formal chat run, then the R1 parallel-request run (both timing). Waits for the lock.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe
while [ -f TIMING_LOCK.txt ]; do sleep 15; done
printf 'who: session2\nwhat: exp_targets FORMAL chats (gpt-oss, Gemma, Qwen4, R1) then R1 parallel requests, timing\nstart: %s\nexpected end: about 70 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
echo "== formal $(date +%T)"
$PY -I session2/exp_targets/chat_bench.py session2/exp_targets/formal_cfg.json session2/exp_targets/formal_runs.jsonl 2>&1 | tail -3
rm -f TIMING_LOCK.txt
echo "== r1 parallel $(date +%T)"
$PY -I session2/exp_targets/r1/r1_parallel.py 2>&1 | tail -10
echo "== done $(date +%T)"
