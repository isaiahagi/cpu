#!/bin/bash
# exp_q35 follow-up (rule written before data, README "Follow-up"): formal chat run of the 4B with the 121,929-row head, then its 30-question test.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe; PYQ=.venv/Scripts/python.exe
while [ -f TIMING_LOCK.txt ]; do sleep 20; done
printf 'who: session2\nwhat: exp_q35 follow-up TIMING (4B chats, 121,929-row head), then its 30-question test\nstart: %s\nexpected end: about 45 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
echo "== chats $(date +%T)"
$PY -I session2/exp_q35/chat_bench.py session2/exp_q35/chat_4b_p122.json session2/exp_q35/chat_runs.jsonl 2>&1 | tail -3
echo "== 30-question 4B p122 $(date +%T)"
$PYQ -I session2/exp_100q/run_eval_local.py --engine-dir session2/build/prunedq/bin --model session2/models_q35/q4B-p121929.gguf --name q35-4b-p121929 --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18098 2>&1 | tail -3
echo "== done $(date +%T)"
