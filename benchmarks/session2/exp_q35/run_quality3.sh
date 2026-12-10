#!/bin/bash
# exp_q35 quality queue 3 (replaces queues 1 and 2, stopped at 10:27: KL could not start its program, and IFEval needs absl,
# which is in the project's main .venv, the one paper 2 used). KL same-top, text controls, then the 0.8B 30-question tests
# (the harness resumes from finished items). The 4B tests run later in their own queue.
cd "$(dirname "$0")/../.." || exit 1
R=$(pwd); W=$(cygpath -w "$R"); PY=session2/.venv/Scripts/python.exe; PYQ=.venv/Scripts/python.exe; Q=session2/exp_q35
while [ -f TIMING_LOCK.txt ]; do sleep 30; done
printf 'who: session2\nwhat: exp_q35 quality queue 3 (KL same-top, text controls, 0.8B 30-question tests)\nstart: %s\nexpected end: about 60 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
PQ="$W\\session2\\build\\prunedq\\bin\\llama-perplexity.exe"
echo "== KL 0.8B $(date +%T)"
LLAMA_PRUNED_HEAD=0 KLD_ENGINE="$PQ" $PY -I $Q/kld_q35.py base session2/models_q35/q08-p65536.gguf q08full || exit 1
$PY -I $Q/kld_q35.py cmp models/qwen35_mtp/Qwen3.5-0.8B-Q4_0.gguf q08full "official program, stock file (build control)"
LLAMA_PRUNED_HEAD=0 KLD_ENGINE="$PQ" $PY -I $Q/kld_q35.py cmp session2/models_q35/q08-p98304.gguf q08full "same program, head off, other file (self control)"
for N in 65536 98304 121929; do KLD_ENGINE="$PQ" $PY -I $Q/kld_q35.py cmp session2/models_q35/q08-p$N.gguf q08full "pruned head $N rows"; done
rm -f models/variants/kld_base_q08full.bin
echo "== KL 4B $(date +%T)"
LLAMA_PRUNED_HEAD=0 KLD_ENGINE="$PQ" $PY -I $Q/kld_q35.py base session2/models_q35/q4B-p65536.gguf q4full || exit 1
$PY -I $Q/kld_q35.py cmp models/qwen35_mtp/Qwen3.5-4B-Q4_0.gguf q4full "4B official program, stock file (build control)"
KLD_ENGINE="$PQ" $PY -I $Q/kld_q35.py cmp session2/models_q35/q4B-p65536.gguf q4full "4B pruned head 65536 rows"
rm -f models/variants/kld_base_q4full.bin
echo "== text controls $(date +%T)"
$PY -I $Q/chat_bench.py $Q/chat_ctrl.json $Q/chat_ctrl_runs.jsonl 2>&1 | tail -3
echo "== 30-question tests, 0.8B $(date +%T)"
EV=session2/exp_100q/run_eval_local.py
ev() { $PYQ -I $EV --engine-dir "$1" --model "$2" --name "$3" --n-gsm8k 30 --n-humaneval 30 --n-ifeval 30 --slots 6 --threads 8 --no-think --port 18096 "${@:4}" 2>&1 | tail -4; }
ev tools/llama.cpp-b13024 models/qwen35_mtp/Qwen3.5-0.8B-Q4_0.gguf q35-0.8b-q40
ev session2/build/prunedq/bin session2/models_q35/q08-p65536.gguf q35-0.8b-p65536
ev session2/build/prunedq/bin session2/models_q35/q08-p121929.gguf q35-0.8b-p121929
LLAMA_PRUNED_HEAD=0 ev session2/build/prunedq/bin session2/models_q35/q08-p65536.gguf q35-0.8b-headoff
ev session2/build/prunedq/bin session2/models_q35/q08-p65536.gguf q35-0.8b-p65536-mtp1 "--server-args=--spec-type draft-mtp --spec-draft-n-max 1 --no-spec-draft-backend-sampling"
echo "== done $(date +%T)"
