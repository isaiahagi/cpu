#!/bin/bash
# Master unattended chain (runs strictly one job at a time; nothing else should use the CPU).
# order: quality pass 1 (already running) -> pass 2 IFEval -> variance study -> profiling parity gate -> profiling runs
#        -> context probe (to 8192) -> depth-8192 headline speed.  Each step logs to results/raw/.
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
log() { echo "$(date -Is) $*" >> results/raw/chain_console.txt; }
until grep -q "ALL DONE" results/raw/run_all_quality_pass1_console.txt 2>/dev/null; do sleep 30; done
log "pass1 done; starting IFEval pass"
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/quality/run_all_quality.ps1 -Tasks ifeval > results/raw/run_all_quality_pass2_ifeval_console.txt 2>&1
log "pass2 done; variance study"
$PY benchmarks/decode/variance_study.py 5 > results/raw/variance_study_console.txt 2>&1
log "variance done; profiling parity gate"
$PY benchmarks/profiling/run_profile.py parity 5 > results/raw/parity_console.txt 2>&1
if grep -q "Overall gate: PASS" results/parity_gate.md 2>/dev/null; then
  log "parity PASS; profiling runs"
  $PY benchmarks/profiling/run_profile.py profile 3 > results/raw/profile_console.txt 2>&1
  log "profiling done"
else
  log "parity gate FAILED or missing: profiling runs SKIPPED (see results/parity_gate.md)"
fi
log "context probe"
$PY benchmarks/decode/context_probe.py > results/raw/context_probe_console.txt 2>&1
log "depth 8192 headline run"
powershell -NoProfile -ExecutionPolicy Bypass -File benchmarks/decode/run_depth8192.ps1 > results/raw/run_depth8192_console.txt 2>&1
log "CHAIN_DONE"
echo CHAIN_DONE > results/raw/chain_done.txt
