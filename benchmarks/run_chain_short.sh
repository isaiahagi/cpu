#!/bin/bash
# Short research cycle (target 2-3 h). Strictly sequential; nothing else should use the CPU.
# Priority order: 1 parity gate -> 2 CPU profiling (only if the gate passes) -> 3 SmallThinker 8k headline (official binary)
#                 -> 4 SmallThinker context probe -> 5 preliminary quality (30 items per benchmark per model, fastest models first,
#                 no new model started after the deadline). The long evaluation (run_chain.sh) is paused; see results/checkpoints/.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
LOG=results/raw/chain_short_console.txt
log() { echo "$(date -Is) $*" >> $LOG; }
T0=$(date +%s)
log "START short chain"

log "1/5 parity gate (3 configs x 4 builds x 5 launches)"
$PY benchmarks/profiling/run_profile.py parity 5 > results/raw/parity_console.txt 2>&1

if grep -q "Overall gate: PASS" results/parity_gate.md 2>/dev/null; then
  log "2/5 parity PASS -> profiling runs (3 launches per config)"
  $PY benchmarks/profiling/run_profile.py profile 3 > results/raw/profile_console.txt 2>&1
else
  log "2/5 parity gate FAILED or missing -> profiling SKIPPED (see results/parity_gate.md)"
fi

log "3/5 SmallThinker depth-8192 headline (official binary, 5 reps, 4 threads)"
$PY benchmarks/decode/run_speed.py --engine-dir tools/llama.cpp-b13024 --model models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf \
    --name smallthinker-4b-a0.6b-q4_0 --stages main --depths 8192 --main-threads 4 --reps 5 > results/raw/st8192_console.txt 2>&1

log "4/5 SmallThinker context probe (depths 0,512,2048,4096,8192; fa auto vs fa0; plus thread sensitivity)"
$PY benchmarks/decode/context_probe.py smallthinker-4b-a0.6b-q4_0 0,512,2048,4096,8192 base,fa0 > results/raw/context_probe_console.txt 2>&1

DEADLINE=$(date -d "@$((T0 + 135*60))" +%Y-%m-%dT%H:%M:%S)   # no NEW model starts after T0+135 min (estimated: Qwen3-4B starts ~T0+122, the two slow 4B models are deferred)
log "5/5 preliminary quality 30/30/30, no new model after $DEADLINE"
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/quality/run_all_quality.ps1 -Tasks gsm8k,humaneval,ifeval \
    -NGsm 30 -NHe 30 -NIfeval 30 -Deadline "$DEADLINE" > results/raw/quality_prelim_console.txt 2>&1

log "CHAIN_SHORT_DONE"
echo CHAIN_SHORT_DONE > results/raw/chain_short_done.txt
