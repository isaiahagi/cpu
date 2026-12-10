#!/bin/bash
# Waits for TIMING_LOCK.txt to disappear (exp_q35 quality queue 3), then: (1) the model-target PILOT chats (timing-like, lock held,
# quiet), (2) the exp_q35 4B 30-question tests (not timed).
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe; PYQ=.venv/Scripts/python.exe
while [ -f TIMING_LOCK.txt ]; do sleep 20; done
printf 'who: session2\nwhat: exp_targets PILOT chats (R1, Qwen4, Gemma 4 12B, gpt-oss-20b), then exp_q35 4B 30-question tests\nstart: %s\nexpected end: pilots about 40 minutes later, then about 60 minutes of tests\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
echo "== pilot $(date +%T) free MB $(powershell -NoProfile -Command '[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)')"
$PY -I session2/exp_targets/chat_bench.py session2/exp_targets/pilot_cfg.json session2/exp_targets/pilot_runs.jsonl 2>&1 | tail -40
echo "== 4B 30-question tests $(date +%T)"
EV=session2/exp_100q/run_eval_local.py
ev() { $PYQ -I $EV --engine-dir "$1" --model "$2" --name "$3" --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18097 "${@:4}" 2>&1 | tail -4; }
ev tools/llama.cpp-b13024 models/qwen35_mtp/Qwen3.5-4B-Q4_0.gguf q35-4b-q40
ev session2/build/prunedq/bin session2/models_q35/q4B-p65536.gguf q35-4b-p65536
echo "== done $(date +%T)"
