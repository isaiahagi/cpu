#!/bin/bash
# exp_100b quality: text control, then 30-question tests (stock, head off, p91, p65). Heavy, not timed.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe; PYQ=.venv/Scripts/python.exe
while [ -f TIMING_LOCK.txt ]; do sleep 15; done
printf 'who: session2\nwhat: exp_100b quality (text control, 30-question tests on Qwen2.5-0.5B)\nstart: %s\nexpected end: about 25 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
$PY -I session2/exp_100b/chat_bench.py session2/exp_100b/ctrl_cfg.json session2/exp_100b/ctrl_runs.jsonl 2>&1 | tail -1
EV=session2/exp_100q/run_eval_local.py
ev() { $PYQ -I $EV --engine-dir "$1" --model "$2" --name "$3" --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18100 2>&1 | tail -1; }
ev tools/llama.cpp-b13024 models/qwen25_05b/qwen2.5-0.5b-instruct-q4_0.gguf q25-05-q40
LLAMA_PRUNED_HEAD=0 ev session2/build/prunedq3/bin session2/models_100b/q25-05-p91349.gguf q25-05-headoff
ev session2/build/prunedq3/bin session2/models_100b/q25-05-p91349.gguf q25-05-p91349
ev session2/build/prunedq3/bin session2/models_100b/q25-05-p65536.gguf q25-05-p65536
echo "== done $(date +%T)"
