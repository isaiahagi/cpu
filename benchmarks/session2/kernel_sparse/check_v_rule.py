"""Append the purpose and rule of check V to kernel_sparse/README.md, then print its SHA256. usage: python -I vcheck_rule.py SESSION2_DIR"""
import datetime, hashlib, io, os, sys
S2 = sys.argv[1]
now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
txt = (
    "\n## Extra check V: which up op ran (purpose and rule written %s, BEFORE running it)\n"
    "Found while preparing the publish note: none of the E logs contains the patch's one-time lines (`llama_sparse_up_mode: LLAMA_SPARSE_UP = N (...)`, "
    "`build_moe_ffn: up of the MoE layers computed by the ... up op`, or either fallback warning), although `-lv 4` was added for them. Reason, from reading the b13024 source "
    "(not run): `common/fit.cpp` first loads the model and builds a graph to measure memory, and while it does so it turns libllama INFO and WARN lines into DEBUG lines "
    "(`common_fit_log_scope`, log level ERROR when verbosity < 5); `common/log.cpp` maps DEBUG to verbosity 5, which `-lv 4` does not print. The patch prints each line "
    "once per process (a static and `std::call_once`), and the first call happens inside that fit step, so the lines can never appear at `-lv 4`. "
    "Indirect evidence that mode 1 ran the sparse op is in the E logs (`llama_perf_context_print`, not a controlled timing): prompt processing of the 12,288 tokens took "
    "41.5 s in mode 1 (P4) against 51.4 s in mode 2 (P1) and 51.5 s in mode 3 (P7); a mode 1 that fell back to MUL_MAT_ID would run mode 3's code.\n"
    "Check V runs llama-completion with the E2-style arguments of G1 to G5 but `-n 8` and `-lv 5` (so the DEBUG lines print), once per mode 0, 1, 2, 3, under a lock that says "
    "NOT a timing run. Raw `out_check/V0..V3.out/.log`, `out_check/meta.json`.\n"
    "Rule (written before running): PASS if (a) the V1 log shows `LLAMA_SPARSE_UP = 1 (sparse up op)` and `computed by the sparse up op`, (b) the V2 log shows "
    "`LLAMA_SPARSE_UP = 2 (dense up op)` and `computed by the dense up op`, (c) the V3 log shows `LLAMA_SPARSE_UP = 3` and no `computed by` line, (d) the V0 log shows "
    "`LLAMA_SPARSE_UP = 0 (stock)` and no `computed by` line, and (e) no log shows `does not qualify` or `MoE cache is in use`. If (a) or (e) fails for mode 1, "
    "E1 does not show what it claims and is reported as void. If only (b) fails, E1 compares the sparse op with ggml's plain MUL_MAT_ID instead of with the dense op, which is reported.\n"
    % now)
p = os.path.join(S2, 'kernel_sparse', 'README.md')
with io.open(p, 'a', encoding='utf-8', newline='') as f:
    f.write(txt)
h = hashlib.sha256(open(p, 'rb').read()).hexdigest()
print(now, 'appended; README sha256', h)
