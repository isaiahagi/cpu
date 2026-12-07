"""Post-hoc description of exp_s1 (written after both windows; no decision rests on it, the decisions are the README rules as
printed in report_<RUN_ID>.md). Reads launches.jsonl only, runs nothing.
usage: python -I analyze_s1.py SCREEN_RUN_ID CONFIRM_RUN_ID"""
import io, json, math, os, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'benchmarks', 'phase2'))
import stats_helpers as sh  # main session's helper, read-only: welch(a, b) -> mean(b) - mean(a), lo, hi, df

PTYPES = ['code', 'refactor', 'luau', 'json_edit', 'summary', 'essay']
A_RUN, B_RUN = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in io.open(os.path.join(HERE, 'launches.jsonl'), encoding='utf-8')]
reqs = [dict(q, cell=r['cell'], run=r['run_id'], seq=r['seq'], load=r.get('cpu_load_before')) for r in rows for q in r.get('requests', [])]
get = lambda run, c, p, keep=lambda q: True: [q for q in reqs if q['run'] == run and q['cell'] == c and q['prompt_type'] == p and q.get('value') is not None and keep(q)]
shas = lambda qs: sorted({q['text_sha256'][:12] for q in qs})
out = []
w = out.append

def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n

w('## A. Which texts are the same (first 12 hex digits of the text SHA256)\n')
w('| prompt | S1a none | S1b none | S1b p_off_none (v2 server, pruned file, head off) | S1b p_on_none (head on) | official none = p_off_none | p_off_none = p_on_none |')
w('|---|---|---|---|---|---|---|')
for p in PTYPES:
    a, b, off, on = shas(get(A_RUN, 'none', p)), shas(get(B_RUN, 'none', p)), shas(get(B_RUN, 'p_off_none', p)), shas(get(B_RUN, 'p_on_none', p))
    w('| %s | %s | %s | %s | %s | %s | %s |' % (p, ' '.join(a), ' '.join(b), ' '.join(off), ' '.join(on), 'yes' if set(a + b) == set(off) else 'NO', 'yes' if off == on else 'NO'))

w('\n## B. Geometric mean of the speed ratio over none across the six prompt types (S1b, official server)\n')
w('| setting | geometric mean ratio | prompt types with changed text |')
w('|---|---|---|')
cells = []
for r in rows:
    if r['run_id'] == B_RUN and r['cell'] not in cells and r['cell'] != 'none' and not r['cell'].startswith('p_'):
        cells.append(r['cell'])
for c in cells:
    rat, changed = [], []
    for p in PTYPES:
        x, y = get(B_RUN, 'none', p), get(B_RUN, c, p)
        rat.append(st.mean(q['value'] for q in y) / st.mean(q['value'] for q in x))
        if any(q['text_sha256'] not in {z['text_sha256'] for z in x} for q in y):
            changed.append(p)
    w('| %s | %.3f | %s |' % (c, math.exp(st.mean(math.log(v) for v in rat)), ', '.join(changed) or 'none'))

def decide(x, y, same):
    d, lo, hi, df = sh.welch([q['value'] for q in x], [q['value'] for q in y])
    bm = st.mean(q['value'] for q in x)
    overlap = not (min(q['value'] for q in y) > max(q['value'] for q in x) or max(q['value'] for q in y) < min(q['value'] for q in x))
    if same and 100 * d / bm >= 10 and lo > 0:
        dec = 'LEVER'
    elif hi < 0 and not overlap:
        dec = 'HARMFUL'
    else:
        dec = 'neutral' if same else 'text changed'
    return 100 * d / bm, 100 * lo / bm, 100 * hi / bm, dec

w('\n## C. Sensitivity: the S1b decisions without launches whose load before start was above 30 percent or not read\n')
bad = sorted({r['seq'] for r in rows if r['run_id'] == B_RUN and (r.get('cpu_load_before') is None or r['cpu_load_before'] > 30)})
w('Launches left out: %s (seq numbers of run %s).\n' % (bad, B_RUN))
w('| prompt | setting | all launches | without them | same decision |')
w('|---|---|---|---|---|')
keep = lambda q: q['seq'] not in bad
for p in PTYPES:
    for c in cells:
        x, y = get(B_RUN, 'none', p), get(B_RUN, c, p)
        same = all(q['text_sha256'] in {z['text_sha256'] for z in x} for q in y)
        full = decide(x, y, same)
        x2, y2 = get(B_RUN, 'none', p, keep), get(B_RUN, c, p, keep)
        part = decide(x2, y2, same) if len(x2) >= 2 and len(y2) >= 2 else None
        w('| %s | %s | %+.1f%% %s | %s | %s |' % (p, c, full[0], full[3], ('%+.1f%% %s (n %d/%d)' % (part[0], part[3], len(x2), len(y2))) if part else 'too few', 'yes' if part and part[3] == full[3] else ('-' if not part else 'NO')))

w('\n## D. Draft acceptance (accepted / drafted, all requests of the cell)\n')
w('| prompt | ' + ' | '.join(cells + ['p_off_best', 'p_on_best']) + ' |')
w('|---|' + '---|' * (len(cells) + 2))
for p in PTYPES:
    vals = []
    for c in cells + ['p_off_best', 'p_on_best']:
        qs = get(B_RUN, c, p)
        dn, da = sum(q['draft_n'] or 0 for q in qs), sum(q['draft_n_accepted'] or 0 for q in qs)
        vals.append('%d/%d (%.0f%%)' % (da, dn, 100 * da / dn) if dn else '0/0')
    w('| %s | %s |' % (p, ' | '.join(vals)))

w('\n## E. Absolute speeds: pruned head plus speculation against speculation alone on the official program (S1b)\n')
w('Different programs (v2 server: MSVC build of b13024 plus the session2 head patch; official: the b13024 release), so the texts differ too (table A). Descriptive only.\n')
w('| prompt | official none | official mod_k24_d64_min48 | v2 p_on_none | v2 p_on_best (head on, mod_k24_d64_min48) | p_on_best vs official mod_k24 (percent, 95% interval) |')
w('|---|---|---|---|---|---|')
for p in PTYPES:
    n, m, on0, on1 = (get(B_RUN, c, p) for c in ('none', 'mod_k24_d64_min48', 'p_on_none', 'p_on_best'))
    d, lo, hi, df = sh.welch([q['value'] for q in m], [q['value'] for q in on1])
    bm = st.mean(q['value'] for q in m)
    f = lambda qs: '%.2f' % st.mean(q['value'] for q in qs)
    w('| %s | %s | %s | %s | %s | %+.1f (%+.1f to %+.1f) |' % (p, f(n), f(m), f(on0), f(on1), 100 * d / bm, 100 * lo / bm, 100 * hi / bm))

w('\n## F. Where the changed texts first differ (60 characters of each text from 30 before the first difference)\n')
def show(run, ref_cell, cell, p):
    ref = get(run, ref_cell, p)[0]['text']
    for q in get(run, cell, p):
        if q['text_sha256'] != get(run, ref_cell, p)[0]['text_sha256']:
            i = first_diff(q['text'], ref)
            s = max(0, i - 30)
            w('- %s, %s against %s, %s: first difference at character %d.' % (run, cell, ref_cell, p, i))
            w('  - %s: `%s`' % (ref_cell, ref[s:s + 60].replace('\n', '\\n').replace('`', "'")))
            w('  - %s: `%s`' % (cell, q['text'][s:s + 60].replace('\n', '\\n').replace('`', "'")))
            return
for run, rc, c, p in [(B_RUN, 'none', 'sim_k12_d48', 'summary'), (A_RUN, 'none', 'sim_k4_d8', 'essay'), (A_RUN, 'none', 'mapk_k12_d48', 'summary'),
                      (B_RUN, 'p_on_none', 'p_on_best', 'luau'), (B_RUN, 'p_off_none', 'p_off_best', 'summary')]:
    show(run, rc, c, p)

w('\n## G. Load before each launch\n')
for run in (A_RUN, B_RUN):
    ls = [(r['seq'], r['cell'], r.get('cpu_load_before')) for r in rows if r['run_id'] == run]
    w('- %s: %d launches; not read: %s; above 30 percent: %s.' % (run, len(ls), [s for s, c, l in ls if l is None] or 'none', [(s, c, l) for s, c, l in ls if l is not None and l > 30] or 'none'))

text = '\n'.join(out) + '\n'
io.open(os.path.join(HERE, 'analysis_s1.md'), 'w', encoding='utf-8', newline='\n').write('# exp_s1 post-hoc description (analyze_s1.py)\n\n' + text)
print(text)
