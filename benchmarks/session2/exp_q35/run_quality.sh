#!/bin/bash
# exp_q35 quality queue (heavy, not timing): KL same-top checks, then the 30-question tests. Holds TIMING_LOCK.txt.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); PY=session2/.venv/Scripts/python.exe; Q=session2/exp_q35
[ -f TIMING_LOCK.txt ] && { echo "LOCK EXISTS"; cat TIMING_LOCK.txt; exit 1; }
printf 'who: session2\nwhat: exp_q35 quality queue (KL same-top, 30-question tests on Qwen3.5-0.8B and 4B)\nstart: %s\nexpected end: about 90 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
PQ=session2/build/prunedq/bin/llama-perplexity.exe
echo "== KL 0.8B $(date +%T)"
LLAMA_PRUNED_HEAD=0 KLD_ENGINE=$PQ $PY -I $Q/kld_q35.py base session2/models_q35/q08-p65536.gguf q08full
$PY -I $Q/kld_q35.py cmp models/qwen35_mtp/Qwen3.5-0.8B-Q4_0.gguf q08full "official program, stock file (build control)"
for N in 65536 98304 121929; do KLD_ENGINE=$PQ $PY -I $Q/kld_q35.py cmp session2/models_q35/q08-p$N.gguf q08full "pruned head $N rows"; done
rm -f models/variants/kld_base_q08full.bin
echo "== KL 4B $(date +%T)"
LLAMA_PRUNED_HEAD=0 KLD_ENGINE=$PQ $PY -I $Q/kld_q35.py base session2/models_q35/q4B-p65536.gguf q4full
KLD_ENGINE=$PQ $PY -I $Q/kld_q35.py cmp session2/models_q35/q4B-p65536.gguf q4full "4B pruned head 65536 rows"
rm -f models/variants/kld_base_q4full.bin
echo "== 30-question tests $(date +%T)"
EV=session2/exp_100q/run_eval_local.py
ev() { $PY -I $EV --engine-dir "$1" --model "$2" --name "$3" --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18095 2>&1 | tail -4; }
ev tools/llama.cpp-b13024 models/qwen35_mtp/Qwen3.5-0.8B-Q4_0.gguf q35-0.8b-q40
ev session2/build/prunedq/bin session2/models_q35/q08-p65536.gguf q35-0.8b-p65536
ev session2/build/prunedq/bin session2/models_q35/q08-p121929.gguf q35-0.8b-p121929
ev tools/llama.cpp-b13024 models/qwen35_mtp/Qwen3.5-4B-Q4_0.gguf q35-4b-q40
ev session2/build/prunedq/bin session2/models_q35/q4B-p65536.gguf q35-4b-p65536
echo "== done $(date +%T)"
