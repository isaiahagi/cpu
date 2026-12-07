"""Exactness tests of the sparse expert-up build (rule and plan: README.md). No timing of any kind.

usage (any directory):
  run_tests.py                 run every step not yet done (in ORDER), then analyze
  run_tests.py STEP [STEP...]  run these steps (redone even if done before), then analyze
  run_tests.py analyze         only analyze the outputs in out/

Each step is one program run (one heavy step at a time) at BelowNormal priority with LLAMA_SPARSE_UP set for that step.
Before each step TIMING_LOCK.txt in the project root is read: if it exists and does not say "NOT a timing run", the
script stops (exit code 3) without polling. Raw outputs: out/STEP.out (stdout), out/STEP.log (stderr), out/STEP.rc.
"""
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
BIN = os.path.join(HERE, 'build', 'bin')
MODEL = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
TEXT = os.path.join(ROOT, 'models', 'variants', 'kld_text.txt')
PROMPT = os.path.join(HERE, 'prompt.txt')
OUT = os.path.join(HERE, 'out')
LOCK = os.path.join(ROOT, 'TIMING_LOCK.txt')
BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
THREADS = 8
LOGV = ['-lv', '4']  # log verbosity 4 shows libllama's INFO lines (mode, op in use, buffer sizes); no effect on computation


def exe(name):
    return os.path.join(BIN, name + '.exe')


def ppl_cmd(base, compare):
    c = [exe('llama-perplexity'), '-m', MODEL, '-f', TEXT, '-c', '512', '-b', '512', '--chunks', '24', '-t', str(THREADS),
         '--kl-divergence-base', os.path.join(OUT, base)] + LOGV
    return c + ['--kl-divergence'] if compare else c


def gen_cmd(n=512, threads=THREADS):
    return [exe('llama-completion'), '-m', MODEL, '-f', PROMPT, '-n', str(n), '--temp', '0', '--seed', '42', '--ignore-eos',
            '-no-cnv', '--no-display-prompt', '-c', '4096', '-t', str(threads)] + LOGV


# step: (LLAMA_SPARSE_UP, command, what)
STEPS = {
    'S0': (0, gen_cmd(32), 'smoke, 32 tokens'),
    'S1': (1, gen_cmd(32), 'smoke, 32 tokens'),
    'S2': (2, gen_cmd(32), 'smoke, 32 tokens'),
    'S3': (3, gen_cmd(32), 'smoke, 32 tokens'),
    'G1': (2, gen_cmd(), 'greedy 512, dense op'),
    'G2': (1, gen_cmd(), 'greedy 512, sparse op (E1-gen vs G1)'),
    'G3': (0, gen_cmd(), 'greedy 512, stock repacked (E2 vs G2)'),
    'G4': (3, gen_cmd(), 'greedy 512, stock MUL_MAT_ID plain up (E0 vs G1)'),
    'G5': (1, gen_cmd(threads=3), 'greedy 512, sparse op, 3 threads (E1-threads vs G2)'),
    'G6': (2, gen_cmd(threads=3), 'greedy 512, dense op, 3 threads (only if G5 differs from G2)'),
    'P1': (2, ppl_cmd('kld_base_m2.bin', False), 'base file, dense op'),
    'P2': (2, ppl_cmd('kld_base_m2.bin', True), 'control: dense op vs its own base'),
    'P3': (1, ppl_cmd('kld_base_m2.bin', True), 'E1: sparse op vs dense base'),
    'P4': (1, ppl_cmd('kld_base_m1.bin', False), 'base file, sparse op (E1-bin, E1-PPL)'),
    'P5': (0, ppl_cmd('kld_base_m0.bin', False), 'base file, stock repacked'),
    'P6': (1, ppl_cmd('kld_base_m0.bin', True), 'E2: sparse op vs stock base'),
    'P7': (3, ppl_cmd('kld_base_m2.bin', True), 'E0: stock MUL_MAT_ID plain up vs dense base'),
}
ORDER = ['S0', 'S1', 'S2', 'S3', 'G1', 'G2', 'G3', 'G4', 'G5', 'P1', 'P2', 'P3', 'P4', 'P5', 'P6', 'P7']


def rel(p):
    return os.path.relpath(p, ROOT).replace('\\', '/') if os.path.isabs(p) and p.startswith(ROOT) else p


def lock_allows():
    if not os.path.exists(LOCK):
        return True, None
    t = open(LOCK, encoding='utf-8', errors='replace').read()
    return re.search(r'not a timing run', t, re.I) is not None, t


def path(name, ext):
    return os.path.join(OUT, name + ext)


def done(name):
    p = path(name, '.rc')
    return os.path.exists(p) and open(p).read().strip() == '0'


def run_step(name):
    ok, t = lock_allows()
    if not ok:
        print(f'STOP before step {name}: TIMING_LOCK.txt does not say NOT a timing run:\n{t}')
        sys.exit(3)
    mode, cmd, what = STEPS[name]
    env = dict(os.environ)
    env['LLAMA_SPARSE_UP'] = str(mode)
    print(f'{datetime.datetime.now():%H:%M:%S} step {name} LLAMA_SPARSE_UP={mode}: {what}', flush=True)
    if os.path.exists(path(name, '.out')):
        # a rerun keeps the earlier raw outputs as STEP.prevK.*
        k = 1
        while os.path.exists(path(f'{name}.prev{k}', '.out')):
            k += 1
        for ext in ('.out', '.log', '.rc'):
            if os.path.exists(path(name, ext)):
                os.replace(path(name, ext), path(f'{name}.prev{k}', ext))
    with open(path(name, '.out'), 'wb') as fo, open(path(name, '.log'), 'wb') as fe:
        fe.write(f'# step {name}, LLAMA_SPARSE_UP={mode}, cmd: {" ".join(rel(c) for c in cmd)}\n'.encode())
        fe.flush()
        r = subprocess.run(cmd, env=env, stdout=fo, stderr=fe, cwd=HERE, creationflags=BELOW_NORMAL_PRIORITY_CLASS)
    open(path(name, '.rc'), 'w').write(f'{r.returncode}\n')
    with open(path('steps', '.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps({'step': name, 'mode': mode, 'what': what, 'cmd': [rel(c) for c in cmd], 'rc': r.returncode,
                            'finished': datetime.datetime.now().isoformat(timespec='seconds')}) + '\n')
    if r.returncode != 0:
        print(f'step {name} failed with exit code {r.returncode}; see out/{name}.log')
        sys.exit(4)


# ---- analysis ----

def read(name, ext):
    p = path(name, ext)
    return open(p, encoding='utf-8', errors='replace').read() if os.path.exists(p) else None


def sha256(p):
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


CHUNK_RE = re.compile(r'^\s*\d+\s+-?[\d.]+ ± ')


def kl_result_lines(name):
    """per-chunk table lines and the whole statistics block of a --kl-divergence run"""
    out, log = read(name, '.out'), read(name, '.log')
    if out is None:
        return None
    lines = (out + '\n' + (log or '')).splitlines()
    res, inside = [], False
    for ln in lines:
        if '====== Perplexity statistics ======' in ln:
            inside = True
        if inside or CHUNK_RE.match(ln):
            res.append(ln.rstrip())
        if ln.startswith('Same top p:'):
            inside = False
    return res


def kl_values(lines):
    t = '\n'.join(lines or [])
    pats = {'mean_ppl_q': r'Mean PPL\(Q\)\s*:\s*(\S+ ± \S+)', 'mean_ppl_base': r'Mean PPL\(base\)\s*:\s*(\S+ ± \S+)',
            'mean_kld': r'Mean\s+KLD:\s*(\S+ ± \S+)', 'max_kld': r'Maximum KLD:\s*(\S+)', 'p999_kld': r'99\.9%\s+KLD:\s*(\S+)',
            'p99_kld': r'99\.0%\s+KLD:\s*(\S+)', 'median_kld': r'Median\s+KLD:\s*(\S+)', 'min_kld': r'Minimum KLD:\s*(\S+)',
            'rms_dp': r'RMS Δp\s*:\s*(\S+ ± \S+ %)', 'same_top_p': r'Same top p:\s*(\S+ ± \S+ %)'}
    v = {}
    for k, p in pats.items():
        m = re.search(p, t)
        v[k] = m.group(1) if m else None
    return v


def base_ppl(name):
    out, log = read(name, '.out'), read(name, '.log')
    if out is None:
        return None
    t = out + '\n' + (log or '')
    m = re.search(r'Final estimate: PPL = (\S+) \+/- (\S+)', t)
    return {'chunks': re.findall(r'\[(\d+)\]([\d.]+),', t), 'final': f'{m.group(1)} +/- {m.group(2)}' if m else None}


def evidence(name):
    log = read(name, '.log') or ''
    m = re.search(r'LLAMA_SPARSE_UP = (\d)', log)
    op = re.search(r'computed by the (sparse|dense) up op', log)
    bufs = re.findall(r'(\S+) model buffer size\s*=\s*([\d.]+) MiB', log)
    warn = re.findall(r'build_moe_ffn: LLAMA_SPARSE_UP is set, but[^\n]*', log)
    return {'mode_logged': int(m.group(1)) if m else None, 'op_logged': op.group(1) if op else None,
            'model_buffers_MiB': {k: float(v) for k, v in bufs}, 'fallback_warnings': warn}


def first_diff(a, b):
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    if i == n and len(a) == len(b):
        return None
    ctx = lambda s: s.decode('utf-8', errors='replace')
    return {'byte_offset': i, 'len_a': len(a), 'len_b': len(b), 'common_tail_before': ctx(a[max(0, i - 120):i]),
            'a_from_there': ctx(a[i:i + 160]), 'b_from_there': ctx(b[i:i + 160])}


def gen_cmp(x, y):
    px, py = path(x, '.out'), path(y, '.out')
    if not (os.path.exists(px) and os.path.exists(py)):
        return None
    a, b = open(px, 'rb').read(), open(py, 'rb').read()
    return {'identical': a == b, 'bytes': [len(a), len(b)], 'sha256': [hashlib.sha256(a).hexdigest(), hashlib.sha256(b).hexdigest()],
            'first_diff': first_diff(a, b)}


def lines_cmp(x, y):
    a, b = kl_result_lines(x), kl_result_lines(y)
    if a is None or b is None:
        return None
    diff = next(({'line': i, x: a[i] if i < len(a) else None, y: b[i] if i < len(b) else None}
                 for i in range(max(len(a), len(b))) if (a[i] if i < len(a) else None) != (b[i] if i < len(b) else None)), None)
    return {'identical': a == b and len(a) > 0, 'n_lines': [len(a), len(b)], 'first_difference': diff}


def analyze():
    R = {'binaries_sha256': {n: sha256(exe(n)) for n in ('llama-perplexity', 'llama-completion')},
         'steps_done': [s for s in STEPS if done(s)], 'evidence': {s: evidence(s) for s in STEPS if read(s, '.log')}}
    kl = {s: kl_values(kl_result_lines(s)) for s in ('P2', 'P3', 'P6', 'P7') if read(s, '.out')}
    R['kl'] = kl
    R['base_ppl'] = {s: base_ppl(s) for s in ('P1', 'P4', 'P5') if read(s, '.out')}
    R['base_files_sha256'] = {f: sha256(os.path.join(OUT, f)) for f in ('kld_base_m2.bin', 'kld_base_m1.bin', 'kld_base_m0.bin')}

    e1 = {}
    if 'P3' in kl:
        e1['kl_literal'] = {'mean_kld': kl['P3']['mean_kld'], 'same_top_p': kl['P3']['same_top_p'],
                            'prints_0.000000_and_100.000%': bool(kl['P3']['mean_kld'] and kl['P3']['mean_kld'].startswith('0.000000')
                                                                 and kl['P3']['same_top_p'] and kl['P3']['same_top_p'].startswith('100.000'))}
        if 'P2' in kl:
            e1['kl_control_P2'] = {'mean_kld': kl['P2']['mean_kld'], 'same_top_p': kl['P2']['same_top_p']}
    e1['kl_lines_P3_vs_control_P2'] = lines_cmp('P3', 'P2')
    if 'P2' in kl and 'P3' in kl:
        e1['ppl_q_P3_vs_P2'] = {'P3': kl['P3']['mean_ppl_q'], 'P2': kl['P2']['mean_ppl_q'], 'equal': kl['P3']['mean_ppl_q'] == kl['P2']['mean_ppl_q']}
    bp = R['base_ppl']
    if 'P1' in bp and 'P4' in bp:
        e1['final_ppl_P4_vs_P1'] = {'P4': bp['P4']['final'], 'P1': bp['P1']['final'],
                                    'final_equal': bp['P4']['final'] == bp['P1']['final'] and bp['P1']['final'] is not None,
                                    'chunks_equal': bp['P4']['chunks'] == bp['P1']['chunks'] and len(bp['P1']['chunks']) == 24}
    h = R['base_files_sha256']
    if h['kld_base_m1.bin'] and h['kld_base_m2.bin']:
        e1['base_files_m1_vs_m2_identical'] = h['kld_base_m1.bin'] == h['kld_base_m2.bin']
    e1['gen_G2_vs_G1'] = gen_cmp('G2', 'G1')
    R['E1'] = e1

    e2 = {}
    if 'P6' in kl:
        e2['kl_P6'] = kl['P6']
    if 'P5' in bp:
        e2['stock_final_ppl_P5'] = bp['P5']['final']
    if 'P4' in bp:
        e2['sparse_final_ppl_P4'] = bp['P4']['final']
    e2['gen_G2_vs_G3'] = gen_cmp('G2', 'G3')
    R['E2'] = e2

    R['E0'] = {'kl_lines_P7_vs_control_P2': lines_cmp('P7', 'P2'), 'gen_G4_vs_G1': gen_cmp('G4', 'G1')}
    R['E1_threads'] = {'gen_G5_vs_G2': gen_cmp('G5', 'G2'), 'gen_G6_vs_G1': gen_cmp('G6', 'G1')}
    R['smoke'] = {s: {'rc': (read(s, '.rc') or '').strip(), 'text_head': (read(s, '.out') or '')[:200]} for s in ('S0', 'S1', 'S2', 'S3')}
    with open(path('results', '.json'), 'w', encoding='utf-8') as f:
        json.dump(R, f, indent=1, ensure_ascii=False)
    print(json.dumps({k: R[k] for k in ('steps_done', 'E1', 'E2', 'E0', 'E1_threads')}, indent=1, ensure_ascii=False))


def main():
    os.makedirs(OUT, exist_ok=True)
    args = sys.argv[1:]
    if args == ['analyze']:
        analyze()
        return
    for s in args:
        if s not in STEPS:
            sys.exit(f'unknown step {s}; steps: {" ".join(STEPS)}')
    for s in (args or [s for s in ORDER if not done(s)]):
        run_step(s)
    analyze()


main()
