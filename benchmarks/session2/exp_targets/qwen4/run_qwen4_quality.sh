#!/bin/bash
# Qwen4 expert masking: KL/same-top on the KL text (base = ranked file, masking off), then GSM8K (30) unmasked and masked.
cd "$(dirname "$0")/../../.." || exit 1
R=$(pwd); W=$(cygpath -w "$R"); PY=session2/.venv/Scripts/python.exe; PYQ=.venv/Scripts/python.exe; Q=session2/exp_targets/qwen4
while [ -f TIMING_LOCK.txt ]; do sleep 15; done
printf 'who: session2\nwhat: Qwen4 masking quality (KL, GSM8K), heavy\nstart: %s\nexpected end: about 40 minutes later\n' "$(date '+%Y-%m-%d %H:%M')" > TIMING_LOCK.txt
trap 'rm -f "$R/TIMING_LOCK.txt"' EXIT
PQ="$W\\session2\\build\\prunedq3\\bin\\llama-perplexity.exe"; M=models/qwen4/ranked/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
echo "== KL $(date +%T)"
KLD_ENGINE="$PQ" $PY -I $Q/kld_qwen4.py base $M qwen4full || exit 1
for K in 192 160 128; do LLAMA_EXPERT_KEEP=$K KLD_ENGINE="$PQ" $PY -I $Q/kld_qwen4.py cmp $M qwen4full "keep $K of 256 experts"; done
rm -f models/variants/kld_base_qwen4full.bin
echo "== GSM8K $(date +%T)"
ev() { $PYQ -I session2/exp_100q/run_eval_local.py --engine-dir session2/build/prunedq3/bin --model $M --name "$1" --tasks gsm8k --n-gsm8k 30 --slots 4 --threads 6 --no-think --port 18099 2>&1 | tail -2; }
LLAMA_EXPERT_KEEP=160 ev qwen4-k160
LLAMA_EXPERT_KEEP=192 ev qwen4-k192
ev qwen4-k256
echo "== done $(date +%T)"
