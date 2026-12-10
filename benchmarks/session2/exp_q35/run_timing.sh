#!/bin/bash
# exp_q35 timing queue: llama-bench blocked A/B (spec_q35.json), then the chat run (chat_cfg.json). Quiet window: holds TIMING_LOCK.txt.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe; Q=session2/exp_q35
[ -f TIMING_LOCK.txt ] && { echo "LOCK EXISTS"; cat TIMING_LOCK.txt; exit 1; }
printf 'who: session2\nwhat: exp_q35 TIMING run (llama-bench A/B, then real chats; Qwen3.5 0.8B/2B/4B)\nstart: %s\nexpected end: about 50 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
echo "== llama-bench $(date +%T)"
$PY -I $Q/speed_ab_s2.py $Q/spec_q35.json 2>&1 | tail -30
echo "== chats $(date +%T)"
$PY -I $Q/chat_bench.py $Q/chat_cfg.json $Q/chat_runs.jsonl 2>&1 | tail -5
echo "== done $(date +%T)"
