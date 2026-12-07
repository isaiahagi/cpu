"""session2 exp_s1: speculation sweep on llama-server. Rules: README.md.
usage: python -I s1_window.py plan | smoke | screen | select SCREEN_RUN_ID | confirm | report RUN_ID
  plan     prints both windows' launch orders (the confirmation order needs selection.json), runs nothing
  smoke    NOT a timing run (own lock): every screening setting once with the code prompt at 64 tokens, plus the v2 server with the
           pruned file; checks that each launch starts and answers, and shows whether it drafts
  screen   window S1a (lock TIMING): 18 launches, writes launches.jsonl and report_<RUN_ID>.md
  select   fixed selection rule on the screening data -> selection.json (no lock needed, runs nothing)
  confirm  window S1b (lock TIMING): confirmation and composition launches, report_<RUN_ID>.md
"""
import datetime, hashlib, json, math, os, random, statistics as st, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks', 'phase2'))
import stats_helpers as sh  # read-only use of the project's statistics helpers

OFF_SRV = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-server.exe')
V2_SRV = os.path.join(ROOT, 'session2', 'build', 'tiered2', 'bin', 'llama-server.exe')
ORIG = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
P65 = os.path.join(ROOT, 'session2', 'models_prune', 'st-prune2-65536.gguf')
LOCK = os.path.join(ROOT, 'TIMING_LOCK.txt')
PROMPTS = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
PTYPES = ('code', 'refactor', 'luau', 'json_edit', 'summary', 'essay')
OUT = os.path.join(HERE, 'launches.jsonl')
LOGDIR = os.path.join(HERE, 'server_logs')
SEL = os.path.join(HERE, 'selection.json')
SEED_A, SEED_B = 2026120706, 2026120707
PORT = 18089
URL = 'http://127.0.0.1:%d' % PORT
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def spec_args(name):
    """setting name -> (spec type, extra arguments)"""
    if name == 'none':
        return 'none', []
    kind, rest = name.split('_', 1)
    parts = dict((p[0] if p[0] in 'kd' else p[:3], int(p[1:] if p[0] in 'kd' else p[3:])) for p in rest.split('_'))
    if kind == 'sim':
        return 'ngram-simple', ['--spec-ngram-simple-size-n', str(parts['k']), '--spec-ngram-simple-size-m', str(parts['d'])]
    if kind == 'mapk':
        return 'ngram-map-k', ['--spec-ngram-map-k-size-n', str(parts['k']), '--spec-ngram-map-k-size-m', str(parts['d'])]
    if kind == 'mod':
        return 'ngram-mod', ['--spec-ngram-mod-n-match', str(parts['k']), '--spec-ngram-mod-n-max', str(parts['d']), '--spec-ngram-mod-n-min', str(parts['min'])]
    raise ValueError(name)

SCREEN = (['sim_k%d_d%d' % (k, d) for k in (4, 8, 12) for d in (8, 16, 32, 48) if not (k == 12 and d == 8)]
          + ['mapk_k12_d48', 'mapk_k4_d16', 'mod_k24_d64_min48', 'mod_k16_d32_min4'])
DEFAULT = 'sim_k12_d48'

def now():
    return datetime.datetime.now().isoformat(timespec='seconds')

def rel(args):
    return [os.path.relpath(a, ROOT).replace('\\', '/') if os.path.isabs(a) else a for a in args]

def cpu_load():
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).LoadPercentage'], capture_output=True, text=True, timeout=20)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None

def http(path, body=None, timeout=300):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))

def chat(text, max_tokens=256):
    j = http('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'temperature': 0, 'seed': 42, 'max_tokens': max_tokens, 'cache_prompt': False})
    t = j.get('timings') or {}
    txt = j['choices'][0]['message'].get('content') or ''
    return {'value': t.get('predicted_per_second'), 'predicted_n': t.get('predicted_n'), 'predicted_ms': t.get('predicted_ms'), 'prompt_n': t.get('prompt_n'),
            'draft_n': t.get('draft_n', 0), 'draft_n_accepted': t.get('draft_n_accepted', 0), 'timings_present': bool(t),
            'text': txt, 'text_sha256': hashlib.sha256(txt.encode('utf-8')).hexdigest()}

def cell_def(cell, comp_setting=None):
    """cell -> (server, model, env changes, setting name)"""
    if cell.startswith('p_'):
        head, which = cell[2:].split('_')
        setting = 'none' if which == 'none' else comp_setting
        return V2_SRV, P65, ({} if head == 'on' else {'LLAMA_PRUNED_HEAD': '0'}), setting
    return OFF_SRV, ORIG, {}, cell

def launch(cell, order, tag, comp_setting=None, max_tokens=256):
    srv, model, envx, setting = cell_def(cell, comp_setting)
    stype, sargs = spec_args(setting)
    env = {k: v for k, v in os.environ.items() if k not in ('LLAMA_PRUNED_HEAD', 'LLAMA_SPARSE_UP', 'LLAMA_ARG_REPACK')}
    env.update(envx)
    env['LLAMA_ARG_SPEC_TYPE'] = stype
    os.makedirs(LOGDIR, exist_ok=True)
    logpath = os.path.join(LOGDIR, '%s_%s.log' % (tag, cell))
    cmd = [srv, '-m', model, '-t', '4', '-c', '4096', '-np', '1', '--host', '127.0.0.1', '--port', str(PORT), '--no-webui', '--spec-type', stype] + sargs
    info = {'setting': setting, 'cmd': rel(cmd), 'env_llama_ggml': {k: v for k, v in sorted(env.items()) if k.startswith(('LLAMA_', 'GGML_'))},
            'server_log': os.path.relpath(logpath, ROOT).replace('\\', '/'), 'requests': []}
    with open(logpath, 'wb') as logf:
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
        try:
            t0 = time.time()
            while True:
                if p.poll() is not None:
                    info['error'] = 'server exited with code %s before ready' % p.returncode
                    return info
                try:
                    if http('/health', timeout=5).get('status') == 'ok':
                        break
                except Exception:
                    pass
                if time.time() - t0 > 180:
                    info['error'] = 'server not ready after 180 s'
                    return info
                time.sleep(0.5)
            info['ready_s'] = round(time.time() - t0, 1)
            w = chat(PROMPTS['warmup'], 32)
            info['warmup'] = {k: w[k] for k in ('value', 'predicted_n', 'draft_n', 'draft_n_accepted', 'timings_present')}
            for ptype in order:
                r = chat(PROMPTS[ptype], max_tokens)
                r.update({'prompt_type': ptype, 'time': now()})
                info['requests'].append(r)
        except Exception as e:
            info['error'] = repr(e)[:500]
        finally:
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=30)
    return info

def take_lock(kind, what, minutes):
    if os.path.exists(LOCK):
        age_h = (time.time() - os.path.getmtime(LOCK)) / 3600
        if age_h < 3:
            raise SystemExit('lock exists (%.2f h old): %s' % (age_h, open(LOCK, encoding='utf-8', errors='replace').read()))
    end = (datetime.datetime.now() + datetime.timedelta(minutes=minutes)).isoformat(timespec='minutes')
    with open(LOCK, 'w', encoding='utf-8') as f:
        f.write('who: session2 (research side session)\nwhat: exp_s1 %s. %s\nstart: %s\nexpected end: %s\n' % (what, kind, now(), end))

def drop_lock():
    if os.path.exists(LOCK) and 'exp_s1' in open(LOCK, encoding='utf-8', errors='replace').read():
        os.remove(LOCK)

def plan_screen():
    rng = random.Random(SEED_A)
    s = list(SCREEN)
    rng.shuffle(s)
    out = []
    for b in range(3):
        cells = ['none'] + s[5 * b:5 * b + 5]
        rng.shuffle(cells)
        for i, c in enumerate(cells):
            po = list(PTYPES)
            rng.shuffle(po)
            out.append((b, i, c, po))
    return out

def plan_confirm(sel):
    rng = random.Random(SEED_B)
    comp = ['p_on_none', 'p_on_best', 'p_off_none', 'p_off_best']
    out = []
    for b in range(4):
        cells = list(sel['confirm']) + (comp if b < 3 else [])
        rng.shuffle(cells)
        for i, c in enumerate(cells):
            po = list(PTYPES)
            rng.shuffle(po)
            out.append((b, i, c, po))
    return out

def run_window(kind, plan, minutes, comp_setting=None):
    run_id = datetime.datetime.now().strftime('s1' + kind + '%Y%m%dT%H%M%S')
    take_lock('TIMING.', 'window %s, run %s' % (kind, run_id), minutes)
    try:
        for seq, (b, pos, cell, po) in enumerate(plan):
            load = cpu_load()
            t0 = now()
            res = launch(cell, po, '%s_%03d' % (run_id, seq), comp_setting)
            res.update({'run_id': run_id, 'window': kind, 'seq': seq, 'block': b, 'position': pos, 'cell': cell, 'cpu_load_before': load, 'start': t0, 'end': now()})
            with open(OUT, 'a', encoding='utf-8') as f:
                f.write(json.dumps(res, ensure_ascii=False) + '\n')
            print(seq, 'block', b, cell, res['setting'], [(q['prompt_type'], round(q['value'] or 0, 1), q['draft_n']) for q in res.get('requests', [])], res.get('error', ''), 'load', load, flush=True)
    finally:
        drop_lock()
        print('lock removed:', not os.path.exists(LOCK), now(), flush=True)
    report(run_id)
    return run_id

def rows_of(run_id):
    return [json.loads(l) for l in open(OUT, encoding='utf-8') if json.loads(l).get('run_id') == run_id]

def requests_of(rows):
    return [dict(q, cell=r['cell'], setting=r['setting'], seq=r['seq']) for r in rows for q in r.get('requests', [])]

def select(screen_run):
    reqs = requests_of(rows_of(screen_run))
    sel = {'screen_run': screen_run, 'reference_texts': {}, 'picks': {}, 'ratios': {}}
    none_mean = {}
    for p in PTYPES:
        ref = [q for q in reqs if q['cell'] == 'none' and q['prompt_type'] == p]
        sel['reference_texts'][p] = sorted({q['text_sha256'] for q in ref})
        none_mean[p] = st.mean(q['value'] for q in ref)
        elig = [q for q in reqs if q['cell'] != 'none' and q['prompt_type'] == p and q['text_sha256'] in sel['reference_texts'][p]]
        elig.sort(key=lambda q: -q['value'])
        sel['picks'][p] = [q['cell'] for q in elig[:2]]
    for c in SCREEN:
        qs = {q['prompt_type']: q for q in reqs if q['cell'] == c}
        sel['ratios'][c] = {p: (qs[p]['value'] / none_mean[p] if p in qs else None) for p in PTYPES}
        sel['ratios'][c]['all_text_unchanged'] = all(p in qs and qs[p]['text_sha256'] in sel['reference_texts'][p] for p in PTYPES)
    count = {}
    for p, cs in sel['picks'].items():
        for c in cs:
            count[c] = count.get(c, 0) + 1
    ranked = sorted((c for c in count if c != DEFAULT), key=lambda c: (-count[c], -max(v for k, v in sel['ratios'][c].items() if k in PTYPES and v)))
    sel['pick_counts'] = count
    sel['confirm'] = ['none', DEFAULT] + ranked[:4]
    sel['dropped_by_cap'] = ranked[4:]
    cand = [c for c in SCREEN if sel['ratios'][c]['all_text_unchanged']]
    gm = {c: math.exp(st.mean(math.log(sel['ratios'][c][p]) for p in PTYPES)) for c in cand}
    sel['geomean_ratio'] = gm
    sel['composition'] = max(gm, key=gm.get) if gm else DEFAULT
    sel['written'] = now()
    json.dump(sel, open(SEL, 'w', encoding='utf-8'), indent=1)
    print(json.dumps({k: sel[k] for k in ('picks', 'pick_counts', 'confirm', 'dropped_by_cap', 'composition')}, indent=1))

def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n

def report(run_id):
    rows = rows_of(run_id)
    reqs = requests_of(rows)
    kind = rows[0]['window'] if rows else '?'
    md = ['### session2 exp_s1 window %s, run %s\n' % (kind, run_id),
          'Official b13024 llama-server, original file (composition cells: v2 server, pruned file), 4 threads, one slot, 256 tokens greedy; value = timings.predicted_per_second.\n']
    cells = []
    for r in rows:
        if r['cell'] not in cells:
            cells.append(r['cell'])
    get = lambda c, p: [q for q in reqs if q['cell'] == c and q['prompt_type'] == p and q.get('value') is not None]
    for p in PTYPES:
        md += ['\n#### %s\n' % p, '| cell | setting | requests | mean tok/s | SD | min to max | drafted | accepted | tokens | texts equal to reference |', '|---|---|---|---|---|---|---|---|---|---|']
        refcell = lambda c: 'p_on_none' if c.startswith('p_on') else ('p_off_none' if c.startswith('p_off') else 'none')
        for c in cells:
            qs = get(c, p)
            if not qs:
                continue
            v = [q['value'] for q in qs]
            ref = {q['text_sha256'] for q in get(refcell(c), p)}
            same = sum(q['text_sha256'] in ref for q in qs)
            fd = '' if same == len(qs) or not get(refcell(c), p) else ' (first diff at %s)' % first_diff(next(q['text'] for q in qs if q['text_sha256'] not in ref), get(refcell(c), p)[0]['text'])
            md.append('| %s | %s | %d | %.2f | %.2f | %.1f to %.1f | %d | %d | %.0f | %d of %d%s |' % (
                c, qs[0]['setting'], len(v), st.mean(v), st.stdev(v) if len(v) > 1 else 0, min(v), max(v), sum(q['draft_n'] or 0 for q in qs),
                sum(q['draft_n_accepted'] or 0 for q in qs), st.mean(q['predicted_n'] for q in qs), same, len(qs), fd))
    if kind == 'b':
        md += ['\n#### Decisions (rules in README.md)\n', '| prompt | setting | percent vs none | 95% interval (percent) | ranges overlap | texts unchanged | decision |', '|---|---|---|---|---|---|---|']
        for p in PTYPES:
            x = [q['value'] for q in get('none', p)]
            ref = {q['text_sha256'] for q in get('none', p)}
            for c in cells:
                if c == 'none' or c.startswith('p_'):
                    continue
                qs = get(c, p)
                y = [q['value'] for q in qs]
                if len(x) < 2 or len(y) < 2:
                    continue
                d, lo, hi, df = sh.welch(x, y)
                bm = st.mean(x)
                overlap = not (min(y) > max(x) or max(y) < min(x))
                same = all(q['text_sha256'] in ref for q in qs)
                if same and 100 * d / bm >= 10 and lo > 0:
                    dec = 'LEVER'
                elif hi < 0 and not overlap:
                    dec = 'HARMFUL'
                else:
                    dec = 'neutral' if same else 'text changed'
                md.append('| %s | %s | %+.1f%% | %+.1f to %+.1f | %s | %s | %s |' % (p, c, 100 * d / bm, 100 * lo / bm, 100 * hi / bm, 'yes' if overlap else 'no', 'yes' if same else 'NO', dec))
        md += ['\n#### Composition with the pruned head (v2 server, pruned file)\n', '| prompt | p_off_none | p_off_best | p_on_none | p_on_best | spec ratio head off | spec ratio head on | pruned-head ratio | texts unchanged (on, off) | gains multiply |', '|---|---|---|---|---|---|---|---|---|---|']
        for p in PTYPES:
            m = {c: get(c, p) for c in ('p_off_none', 'p_off_best', 'p_on_none', 'p_on_best')}
            if not all(len(v) >= 2 for v in m.values()):
                continue
            mean = {c: st.mean(q['value'] for q in v) for c, v in m.items()}
            r_off = mean['p_off_best'] / mean['p_off_none']; r_on = mean['p_on_best'] / mean['p_on_none']
            s_on = all(q['text_sha256'] in {z['text_sha256'] for z in m['p_on_none']} for q in m['p_on_best'])
            s_off = all(q['text_sha256'] in {z['text_sha256'] for z in m['p_off_none']} for q in m['p_off_best'])
            md.append('| %s | %.2f | %.2f | %.2f | %.2f | %.3f | %.3f | %.3f | %s, %s | %s |' % (p, mean['p_off_none'], mean['p_off_best'], mean['p_on_none'], mean['p_on_best'], r_off, r_on,
                      mean['p_on_none'] / mean['p_off_none'], 'yes' if s_on else 'NO', 'yes' if s_off else 'NO', 'yes' if (r_on >= 0.9 * r_off and s_on and s_off) else 'no'))
    loads = [r['cpu_load_before'] for r in rows if r.get('cpu_load_before') is not None]
    if loads:
        md.append('\nMachine load before each launch: median %.0f percent, max %.0f. Launches above 30: %s.' % (st.median(loads), max(loads), [r['seq'] for r in rows if (r.get('cpu_load_before') or 0) > 30] or 'none'))
    errs = [(r['seq'], r['cell'], r.get('error')) for r in rows if r.get('error')]
    md.append('Launch errors: %s' % (errs or 'none'))
    md += ['\n#### Every launch\n', '| seq | block | cell | setting | start | end | ready s | load | values (prompt tok/s drafted) |', '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md.append('| %d | %d | %s | %s | %s | %s | %s | %s | %s |' % (r['seq'], r['block'], r['cell'], r['setting'], r['start'], r['end'], r.get('ready_s'), r.get('cpu_load_before'),
                  '; '.join('%s %.1f %d' % (q['prompt_type'], q['value'] or 0, q['draft_n'] or 0) for q in r.get('requests', []))))
    path = os.path.join(HERE, 'report_%s.md' % run_id)
    open(path, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))

def smoke():
    take_lock('NOT a timing run.', 'smoke test (each setting once, code prompt, 64 tokens)', 15)
    try:
        for i, c in enumerate(['none'] + SCREEN + ['p_on_none']):
            r = launch(c, ['code'], 'smoke_%02d' % i, max_tokens=64)
            q = r['requests'][0] if r.get('requests') else {}
            print('%-20s ready %s  tok/s %s  drafted %s accepted %s  timings %s  error %s' % (
                c, r.get('ready_s'), round(q.get('value') or 0, 1), q.get('draft_n'), q.get('draft_n_accepted'), q.get('timings_present'), r.get('error')), flush=True)
    finally:
        drop_lock()
        print('lock removed:', not os.path.exists(LOCK))

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    if mode == 'plan':
        a = plan_screen()
        print('S1a: %d launches' % len(a))
        for x in a:
            print(' ', x[:3], spec_args(x[2]))
        if os.path.exists(SEL):
            b = plan_confirm(json.load(open(SEL, encoding='utf-8')))
            print('S1b: %d launches' % len(b))
    elif mode == 'smoke':
        smoke()
    elif mode == 'screen':
        run_window('a', plan_screen(), 20)
    elif mode == 'select':
        select(sys.argv[2])
    elif mode == 'confirm':
        sel = json.load(open(SEL, encoding='utf-8'))
        run_window('b', plan_confirm(sel), 35, sel['composition'])
    elif mode == 'report':
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
