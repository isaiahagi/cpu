"""Write out_check/V_lines.txt (the relevant log lines with line numbers) and append the check V result to kernel_sparse/README.md. usage: python -I vcheck_result.py SESSION2_DIR"""
import datetime, io, os, re, sys
S2 = sys.argv[1]
K = os.path.join(S2, 'kernel_sparse')
O = os.path.join(K, 'out_check')
pat = re.compile(r'^# step|llama_sparse_up_mode:|build_moe_ffn:|common_fit_params: successfully|does not qualify|MoE cache is in use|common_perf_print: +eval time')
out = ['Check V: the lines of out_check/V0..V3.log that matter, with their line numbers (full logs are about 550 KB each at -lv 5).',
       'Extracted %s by vcheck_result.py; pattern: step header, llama_sparse_up_mode, build_moe_ffn, end of the fit step, fallback warnings, eval time.' % datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '']
for m in range(4):
    name = 'V%d' % m
    lines = io.open(os.path.join(O, name + '.log'), encoding='utf-8', errors='replace').read().split('\n')
    out.append('== %s.log (%d lines) ==' % (name, len(lines)))
    for i, l in enumerate(lines, 1):
        if pat.search(l):
            out.append('%5d: %s' % (i, l.rstrip('\r')))
    txt = io.open(os.path.join(O, name + '.out'), encoding='utf-8', errors='replace').read()
    out.append('       %s.out (8 tokens): %r' % (name, txt))
    out.append('')
io.open(os.path.join(O, 'V_lines.txt'), 'w', encoding='utf-8', newline='\n').write('\n'.join(out))
print('\n'.join(out))
now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
res = ("\n## Result of check V (written %s; MEASURED; lock 'NOT a timing run' 04:16:06 to 04:16:18; raw out_check/V0..V3.out/.log, out_check/meta.json, extract out_check/V_lines.txt)\n"
       "**PASS on all five points.** V1: `LLAMA_SPARSE_UP = 1 (sparse up op)` and `up of the MoE layers computed by the sparse up op`; V2: `LLAMA_SPARSE_UP = 2 (dense up op)` and "
       "`computed by the dense up op`; V3: `LLAMA_SPARSE_UP = 3 (stock MUL_MAT_ID, plain up weights)` and no op line; V0: `LLAMA_SPARSE_UP = 0 (stock)` and no op line; no log has a "
       "fallback warning. Exit code 0 in all four; same llama-completion binary as the E runs (SHA256 b70024e4...46c9, as in out/results.json). In every log these lines come "
       "before `common_fit_params: successfully fit params` (V1: lines 190 and 754, fit ends at line 1943), so they are printed during the fit step, which confirms why `-lv 4` hid them in the E runs. "
       "All four 8-token texts are the same (`## The Digital Memory Vault: How`). A first attempt at 04:15:57 started no program (the script gave Windows a relative program path it did "
       "not resolve; fixed to an absolute path, same arguments; its empty V0 files were overwritten). Environment: LLAMA_ARG_SPEC_TYPE=ngram-simple (user setting; llama-completion does not read it) and LLAMA_SPARSE_UP per step.\n"
       "Meaning: the E runs used the same binary and the same switch, so mode 1 in E1 ran the sparse op and mode 2 the dense op, as the test plan says. This check is on the program's own "
       "log lines in fresh runs, not on the E runs themselves; the E-run evidence remains indirect (the prompt-processing times above).\n" % now)
with io.open(os.path.join(K, 'README.md'), 'a', encoding='utf-8', newline='') as f:
    f.write(res)
print('README appended', now)
