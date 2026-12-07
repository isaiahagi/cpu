"""session2 exp_b0: one timing window, B0 (the built sparse up op in llama-bench) and S0 (the server's n-gram setting). Rules: README.md.
usage: python -I b0_window.py plan | smoke | run | report RUN_ID
  plan    prints the launch order, runs nothing
  smoke   NOT a timing run: one llama-bench launch of b_m0nr_t4 (-r 1) and one server launch (ngram-simple, warm-up + json prompt),
          to check that the arguments parse and that the timings fields exist; own lock that says NOT a timing run
  run     the window: takes TIMING_LOCK.txt (TIMING), runs the plan, writes launches.jsonl and report_<RUN_ID>.md, deletes the lock
"""
import datetime, hashlib, json, os, random, statistics as st, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'benchmarks', 'phase2'))
import stats_helpers as sh  # read-only use of the project's statistics helpers

SP = os.path.join(ROOT, 'session2', 'kernel_sparse', 'build', 'bin')
ST = os.path.join(ROOT, 'session2', 'build', 'stock', 'bin')
SRV = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-server.exe')
ORIG = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
LOCK = os.path.join(ROOT, 'TIMING_LOCK.txt')
PROMPTS = json.load(open(os.path.join(HERE, 'prompts.json'), encoding='utf-8'))
PTYPES = ('essay', 'code', 'json')
OUT = os.path.join(HERE, 'launches.jsonl')
LOGDIR = os.path.join(HERE, 'server_logs')
BLOCKS = 5
SEED = 2026120705
PORT = 18089
URL = 'http://127.0.0.1:%d' % PORT
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

BENCH = {  # cell: (program dir, LLAMA_SPARSE_UP or None, threads, extra args)
    'b_m0_t4': (SP, '0', 4, []), 'b_m1_t4': (SP, '1', 4, []), 'b_m2_t4': (SP, '2', 4, []),
    'b_m0_t3': (SP, '0', 3, []), 'b_m1_t3': (SP, '1', 3, []), 'b_m2_t3': (SP, '2', 3, []),
    'b_m0nr_t4': (SP, '0', 4, ['--repack', '0']), 'b_st_t4': (ST, None, 4, []),
}
SERVER = {'s_none': 'none', 's_simple': 'ngram-simple', 's_mod': 'ngram-mod'}
WARM = [('w_sp', (SP, '0', 4, [])), ('w_st', (ST, None, 4, []))]
COMPARE_B = [('b_m0_t4', 'b_m1_t4'), ('b_m0_t3', 'b_m1_t3'), ('b_m2_t4', 'b_m1_t4'), ('b_m2_t3', 'b_m1_t3'), ('b_m0_t4', 'b_m2_t4'),
             ('b_m0_t4', 'b_m0nr_t4'), ('b_st_t4', 'b_m0_t4'), ('b_m0_t4', 'b_m0_t3'), ('b_m1_t4', 'b_m1_t3'), ('b_m2_t4', 'b_m2_t3')]

def now():
    return datetime.datetime.now().isoformat(timespec='seconds')

def rel(args):
    return [os.path.relpath(a, ROOT).replace('\\', '/') if os.path.isabs(a) else a for a in args]

def env_base():
    return {k: v for k, v in os.environ.items() if k not in ('LLAMA_SPARSE_UP', 'LLAMA_PRUNED_HEAD', 'LLAMA_ARG_REPACK')}

def llama_env(env):
    return {k: v for k, v in sorted(env.items()) if k.startswith(('LLAMA_', 'GGML_'))}

def cpu_load():
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).LoadPercentage'], capture_output=True, text=True, timeout=20)
        return float(r.stdout.strip().splitlines()[0])
    except Exception:
        return None

def bench(spec, reps):
    bindir, mode, threads, extra = spec
    env = env_base()
    if mode is not None:
        env['LLAMA_SPARSE_UP'] = mode
    cmd = [os.path.join(bindir, 'llama-bench.exe'), '-m', ORIG, '-p', '0', '-n', '128', '-r', str(reps), '-t', str(threads), '-o', 'json'] + extra
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', errors='replace', env=env)
    res = {'cmd': rel(cmd), 'rc': r.returncode, 'env_llama_ggml': llama_env(env)}
    if r.returncode != 0:
        res.update({'error': r.stderr[-800:], 'value': None})
        return res
    j = json.loads(r.stdout[r.stdout.index('['):])[0]
    res.update({'samples': j['samples_ts'], 'value': st.median(j['samples_ts']), 'build_commit': j.get('build_commit'),
                'n_threads': j.get('n_threads'), 'repack': j.get('repack', j.get('use_repack'))})
    return res

def http(path, body=None, timeout=300):
    req = urllib.request.Request(URL + path, data=None if body is None else json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'})
    with OPENER.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))

def chat(text):
    j = http('/v1/chat/completions', {'messages': [{'role': 'user', 'content': text}], 'temperature': 0, 'seed': 42,
                                      'max_tokens': 256, 'cache_prompt': False})
    t = j.get('timings') or {}
    txt = j['choices'][0]['message'].get('content') or ''
    return {'value': t.get('predicted_per_second'), 'predicted_n': t.get('predicted_n'), 'predicted_ms': t.get('predicted_ms'),
            'prompt_n': t.get('prompt_n'), 'draft_n': t.get('draft_n', 0), 'draft_n_accepted': t.get('draft_n_accepted', 0),
            'timings_present': bool(t), 'text': txt, 'text_sha256': hashlib.sha256(txt.encode('utf-8')).hexdigest()}

def server_launch(cell, order, tag):
    spec = SERVER[cell]
    env = env_base()
    env['LLAMA_ARG_SPEC_TYPE'] = spec
    os.makedirs(LOGDIR, exist_ok=True)
    logpath = os.path.join(LOGDIR, '%s_%s.log' % (tag, cell))
    cmd = [SRV, '-m', ORIG, '-t', '4', '-c', '4096', '-np', '1', '--host', '127.0.0.1', '--port', str(PORT), '--no-webui', '--spec-type', spec]
    info = {'cmd': rel(cmd), 'env_llama_ggml': llama_env(env), 'server_log': os.path.relpath(logpath, ROOT).replace('\\', '/'), 'requests': []}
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
            w = chat(PROMPTS['warmup'])
            info['warmup'] = {k: w[k] for k in ('value', 'predicted_n', 'draft_n', 'draft_n_accepted', 'timings_present')}
            for ptype in order:
                r = chat(PROMPTS[ptype])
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

def plan():
    rng = random.Random(SEED)
    out = []
    for b in range(BLOCKS):
        out += [(b, -1, w, None) for w, _ in WARM]
        order = list(BENCH) + list(SERVER)
        rng.shuffle(order)
        for i, c in enumerate(order):
            porder = list(PTYPES) if c in SERVER else None
            if porder:
                rng.shuffle(porder)
            out.append((b, i, c, porder))
    return out

def take_lock(kind, what, minutes):
    if os.path.exists(LOCK):
        age_h = (time.time() - os.path.getmtime(LOCK)) / 3600
        if age_h < 3:
            raise SystemExit('lock exists (%.2f h old): %s' % (age_h, open(LOCK, encoding='utf-8', errors='replace').read()))
    end = (datetime.datetime.now() + datetime.timedelta(minutes=minutes)).isoformat(timespec='minutes')
    with open(LOCK, 'w', encoding='utf-8') as f:
        f.write('who: session2 (research side session)\nwhat: exp_b0 %s. %s\nstart: %s\nexpected end: %s\n' % (what, kind, now(), end))

def drop_lock():
    if os.path.exists(LOCK) and 'exp_b0' in open(LOCK, encoding='utf-8', errors='replace').read():
        os.remove(LOCK)

def smoke():
    take_lock('NOT a timing run.', 'smoke test (one llama-bench launch, one server launch)', 10)
    try:
        b = bench(BENCH['b_m0nr_t4'], 1)
        print('bench b_m0nr_t4 -r 1:', {k: b.get(k) for k in ('rc', 'value', 'repack', 'n_threads', 'build_commit', 'error')})
        s = server_launch('s_simple', ['json'], 'smoke')
        print('server:', {k: s.get(k) for k in ('ready_s', 'warmup', 'error', 'server_log')})
        for r in s['requests']:
            print('request:', {k: r[k] for k in ('prompt_type', 'value', 'predicted_n', 'prompt_n', 'draft_n', 'draft_n_accepted', 'timings_present')})
            print('text start:', r['text'][:300].replace('\n', ' | '))
    finally:
        drop_lock()
        print('lock removed:', not os.path.exists(LOCK))

def first_diff(a, b):
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else n

def cmp_row(x, y, a, b, extra=''):
    diff, lo, hi, df = sh.welch(x, y)
    bm = st.mean(x)
    overlap = not (min(y) > max(x) or max(y) < min(x))
    clear = (lo > 0 or hi < 0) and not overlap
    return (f'| {a} | {b} | {diff:+.2f} | {100 * diff / bm:+.1f}% | {100 * lo / bm:+.1f} to {100 * hi / bm:+.1f} | '
            f'{"yes" if overlap else "no"} | {"clear" if clear else "not clear"} |{extra}'), diff, lo, hi, overlap

def report(run_id):
    rows = [json.loads(l) for l in open(OUT, encoding='utf-8')]
    rows = [r for r in rows if r.get('run_id') == run_id]
    meas = [r for r in rows if not r['warmup']]
    getb = lambda c: [r['value'] for r in meas if r['cell'] == c and r.get('value') is not None]
    md = [f'### session2 exp_b0: built sparse up op (B0) and the server n-gram setting (S0)\n',
          f'Run id {run_id}. {BLOCKS} blocks, random order per block (seed {SEED}), one warm-up llama-bench launch per program per block, not counted. '
          'B0 value: llama-bench tg128, median of 3 repeats. S0 value: the server\'s timings.predicted_per_second, 256 tokens greedy.\n',
          '#### B0\n', '| cell | launches | mean tok/s | median | SD | min to max | ms per token |', '|---|---|---|---|---|---|---|']
    for c in BENCH:
        v = getb(c)
        if v:
            md.append(f'| {c} | {len(v)} | {st.mean(v):.2f} | {st.median(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | {1000 / st.mean(v):.3f} |')
    failed = [(r['seq'], r['cell'], r.get('error', '')[:120]) for r in rows if r['cell'] in BENCH and r.get('value') is None]
    if failed:
        md.append(f'\nFailed llama-bench launches: {failed}')
    md += ['\n| base | test | mean diff tok/s | percent of base | 95% interval (percent) | ranges overlap | verdict | ms per token saved |', '|---|---|---|---|---|---|---|---|']
    decision = None
    for a, b in COMPARE_B:
        x, y = getb(a), getb(b)
        if len(x) < 2 or len(y) < 2:
            continue
        saved = 1000 / st.mean(x) - 1000 / st.mean(y)
        line, diff, lo, hi, overlap = cmp_row(x, y, a, b, f' {saved:+.3f} |')
        md.append(line)
        if (a, b) == ('b_m0_t4', 'b_m1_t4'):
            decision = saved >= 0.40 and (lo > 0 or hi < 0) and not overlap and diff > 0
            md_dec = f'\n**B0 decision (rule: m1 at least 0.40 ms faster than m0 at 4 threads, interval excludes 0, no overlap): {"PASS" if decision else "FAIL"}** (saved {saved:+.3f} ms per token).'
    if decision is not None:
        md.append(md_dec)
    md += ['\n#### S0\n', '| cell | prompt | requests | mean tok/s | SD | min to max | mean tokens | drafted | accepted | accepted per drafted |', '|---|---|---|---|---|---|---|---|---|---|']
    reqs = [dict(q, cell=r['cell'], seq=r['seq']) for r in meas if r['cell'] in SERVER for q in r.get('requests', [])]
    gets = lambda c, p: [q['value'] for q in reqs if q['cell'] == c and q['prompt_type'] == p and q.get('value') is not None]
    for p in PTYPES:
        for c in SERVER:
            qs = [q for q in reqs if q['cell'] == c and q['prompt_type'] == p]
            v = gets(c, p)
            if not v:
                continue
            dn = sum(q['draft_n'] or 0 for q in qs); da = sum(q['draft_n_accepted'] or 0 for q in qs)
            md.append(f'| {c} | {p} | {len(v)} | {st.mean(v):.2f} | {st.stdev(v) if len(v) > 1 else 0:.2f} | {min(v):.1f} to {max(v):.1f} | '
                      f'{st.mean([q["predicted_n"] for q in qs]):.0f} | {dn} | {da} | {(da / dn) if dn else 0:.3f} |')
    fails = [(r['seq'], r['cell'], r.get('error')) for r in rows if r['cell'] in SERVER and r.get('error')]
    if fails:
        md.append(f'\nServer launch errors: {fails}')
    md += ['\n| prompt | base | test | mean diff tok/s | percent of base | 95% interval (percent) | ranges overlap | verdict | texts equal to s_none |', '|---|---|---|---|---|---|---|---|---|']
    s0 = []
    for p in PTYPES:
        ref = [q for q in reqs if q['cell'] == 's_none' and q['prompt_type'] == p]
        ref_hashes = {q['text_sha256'] for q in ref}
        for c in ('s_simple', 's_mod'):
            x, y = gets('s_none', p), gets(c, p)
            if len(x) < 2 or len(y) < 2:
                continue
            qs = [q for q in reqs if q['cell'] == c and q['prompt_type'] == p]
            same = sum(q['text_sha256'] in ref_hashes for q in qs)
            fd = None if not ref or not qs else first_diff(qs[0]['text'], ref[0]['text'])
            line, diff, lo, hi, overlap = cmp_row(x, y, 's_none', c, f' {same} of {len(qs)} (s_none distinct texts: {len(ref_hashes)}; first diff at {fd}) |')
            md.append(f'| {p} ' + line)
            if c == 's_simple':
                pct = 100 * diff / st.mean(x)
                lever = pct >= 10 and lo > 0 and same == len(qs) and len(ref_hashes) == 1
                slow = hi < 0
                s0.append(f'{p}: {"LEVER" if lever else "not a lever"}{"; SLOWDOWN of the default setting" if slow else ""} ({pct:+.1f}%)')
    if s0:
        md.append('\n**S0 decision (rule: ngram-simple at least 10% faster than none, interval excludes 0, texts unchanged), per prompt type:** ' + '; '.join(s0) + '.')
    loads = [r['cpu_load_before'] for r in meas if r.get('cpu_load_before') is not None]
    if loads:
        md.append(f'\nMachine load before each measured launch: median {st.median(loads):.0f} percent, max {max(loads):.0f}. Launches above 30: {[r["seq"] for r in meas if (r.get("cpu_load_before") or 0) > 30] or "none"}.')
    md.append('build_commit seen (llama-bench): ' + ', '.join(sorted({f'{r["cell"]}:{r.get("build_commit")}' for r in rows if r.get('build_commit')})))
    md.append('env seen (first launch): ' + json.dumps(rows[0].get('env_llama_ggml')) if rows else '')
    md += ['\n#### Every launch\n', '| seq | block | pos | warm-up | cell | start | end | value | load |', '|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        val = r.get('value')
        if r['cell'] in SERVER:
            val = '; '.join(f'{q["prompt_type"]} {q["value"]:.2f}' for q in r.get('requests', []) if q.get('value') is not None)
        elif val is not None:
            val = f'{val:.2f}'
        md.append(f'| {r["seq"]} | {r["block"]} | {r["position"]} | {"yes" if r["warmup"] else ""} | {r["cell"]} | {r["start"]} | {r["end"]} | {val} | {r.get("cpu_load_before")} |')
    path = os.path.join(HERE, f'report_{run_id}.md')
    open(path, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))

def run():
    run_id = datetime.datetime.now().strftime('b0%Y%m%dT%H%M%S')
    take_lock('TIMING.', 'timing window, run %s (B0 llama-bench cells and S0 server cells)' % run_id, 30)
    try:
        for seq, (b, pos, cell, porder) in enumerate(plan()):
            load = cpu_load()
            t0 = now()
            if cell.startswith('w_'):
                res = bench(dict(WARM)[cell], 1)
            elif cell in BENCH:
                res = bench(BENCH[cell], 3)
            else:
                res = server_launch(cell, porder, '%s_s%03d' % (run_id, seq))
            res.update({'run_id': run_id, 'seq': seq, 'block': b, 'position': pos, 'cell': cell, 'warmup': cell.startswith('w_'),
                        'cpu_load_before': load, 'start': t0, 'end': now()})
            with open(OUT, 'a', encoding='utf-8') as f:
                f.write(json.dumps(res, ensure_ascii=False) + '\n')
            print(seq, 'block', b, 'pos', pos, cell, res.get('value') if cell not in SERVER else [round(q['value'] or 0, 2) for q in res.get('requests', [])],
                  res.get('error', ''), 'load', load, flush=True)
    finally:
        drop_lock()
        print('lock removed:', not os.path.exists(LOCK), now(), flush=True)
    report(run_id)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'plan'
    if mode == 'plan':
        pl = plan()
        print(len(pl), 'launches,', sum(1 for x in pl if not x[2].startswith('w_')), 'measured')
        for x in pl[:13]:
            print(x)
    elif mode == 'smoke':
        smoke()
    elif mode == 'run':
        run()
    elif mode == 'report':
        report(sys.argv[2])
    else:
        raise SystemExit(__doc__)
