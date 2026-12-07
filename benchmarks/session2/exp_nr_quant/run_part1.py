"""Part one of exp_nr_quant (KL only, NOT a timing run): N0, N1, build V1-V3, verify tensors, KL of V1-V3. Rules: README.md.
usage: python -I run_part1.py SESSION2_DIR
Creates the project's TIMING_LOCK.txt (refuses if one exists and is under 3 hours old) and deletes it at the end."""
import datetime, hashlib, json, os, re, subprocess, sys

S2 = os.path.abspath(sys.argv[1])
ROOT = os.path.dirname(S2)
sys.path.insert(0, os.path.join(S2, 'tools'))
import gguf_meta as g                                   # session2's own stdlib GGUF header reader

EXP = os.path.join(S2, 'exp_nr_quant')
OUT = os.path.join(EXP, 'out')
MOD = os.path.join(EXP, 'models')
PPL = os.path.join(S2, 'build', 'stock', 'bin', 'llama-perplexity.exe')
QNT = os.path.join(ROOT, 'tools', 'llama.cpp-b13024', 'llama-quantize.exe')
MODEL = os.path.join(ROOT, 'models', 'SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf')
TEXT = os.path.join(ROOT, 'models', 'variants', 'kld_text.txt')
LOCK = os.path.join(ROOT, 'TIMING_LOCK.txt')
BASE = os.path.join(OUT, 'base_n0.bin')
REF = '3a89c8174ec66166d2ee761a52fb1b0fa70e4f08a4625e2eadaab712b5bf1d09'
EXPERTS = ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps')
VARIANTS = {
    'V1': {'ffn_gate_exps': 'q3_k', 'ffn_up_exps': 'q3_k', 'ffn_down_exps': 'q3_k'},
    'V2': {'ffn_gate_exps': 'q3_k', 'ffn_up_exps': 'q3_k'},
    'V3': {'ffn_gate_exps': 'q2_k', 'ffn_up_exps': 'q2_k', 'ffn_down_exps': 'q2_k'},
}
TYPE_ID = {'q4_0': 2, 'q2_k': 10, 'q3_k': 11}
BLOCK = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34),
         10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 30: (1, 2)}

def now():
    return datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S')

def rel(p):
    return os.path.relpath(p, ROOT).replace('\\', '/') if os.path.isabs(p) and p.startswith(ROOT) else p

def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()

def record(rec):
    with open(os.path.join(OUT, 'steps.jsonl'), 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    print(json.dumps(rec, ensure_ascii=False), flush=True)

def run(step, cmd, what):
    t0 = now()
    with open(os.path.join(OUT, step + '.out'), 'wb') as o, open(os.path.join(OUT, step + '.log'), 'wb') as e:
        rc = subprocess.call(cmd, stdout=o, stderr=e, cwd=ROOT)
    record({'step': step, 'what': what, 'cmd': [rel(c) for c in cmd], 'rc': rc, 'started': t0, 'finished': now()})
    return rc

def ppl_cmd(model, compare, extra=()):
    c = [PPL, '-m', model, '-f', TEXT, '-c', '512', '-b', '512', '--chunks', '24', '-t', '8', '--kl-divergence-base', BASE] + list(extra)
    return c + ['--kl-divergence'] if compare else c

PATS = {'mean_kld': r'Mean\s+KLD:\s+(\S+)\s+\S+\s+(\S+)', 'max_kld': r'Maximum KLD:\s+(\S+)', 'p999_kld': r'99\.9%\s+KLD:\s+(\S+)',
        'median_kld': r'Median\s+KLD:\s+(\S+)', 'same_top': r'Same top p:\s+(\S+)\s+\S+\s+(\S+)', 'ppl_q': r'Mean PPL\(Q\)\s+:\s+(\S+)\s+\S+\s+(\S+)',
        'ppl_base': r'Mean PPL\(base\)\s+:\s+(\S+)', 'ppl_ratio': r'Mean PPL\(Q\)/PPL\(base\)\s+:\s+(\S+)\s+\S+\s+(\S+)', 'rms_dp': r'RMS \S+\s+:\s+(\S+)'}

def parse(step):
    t = open(os.path.join(OUT, step + '.out'), encoding='utf-8', errors='replace').read()
    r = {}
    for k, p in PATS.items():
        m = re.search(p, t)
        r[k] = [x.rstrip('%') for x in m.groups()] if m else None
    return r

def tensors(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        g.rd(f, 'I'); nt = g.rd(f, 'Q'); nkv = g.rd(f, 'Q'); align = 32
        for _ in range(nkv):
            k = g.rstr(f); t = g.rd(f, 'I'); v = g.rval(f, t)
            if k == 'general.alignment':
                align = v
        ts = []
        for _ in range(nt):
            name = g.rstr(f); nd = g.rd(f, 'I'); dims = [g.rd(f, 'Q') for _ in range(nd)]; tt = g.rd(f, 'I'); off = g.rd(f, 'Q')
            ts.append((name, dims, tt, off))
        start = (f.tell() + align - 1) // align * align
    return start, ts

def nbytes(dims, tt):
    n = 1
    for d in dims:
        n *= d
    be, bb = BLOCK[tt]
    assert n % be == 0, (dims, tt)
    return n // be * bb

def tensor_table(path):
    start, ts = tensors(path)
    out = {}
    with open(path, 'rb') as f:
        for name, dims, tt, off in ts:
            f.seek(start + off)
            size = nbytes(dims, tt)
            data = f.read(size)
            assert len(data) == size, name
            out[name] = (tt, dims, hashlib.sha256(data).hexdigest(), size)
    return out

def verify(orig, var, spec):
    problems, exp_bytes = [], 0
    if set(orig) != set(var):
        problems.append('tensor names differ: %s' % sorted(set(orig) ^ set(var))[:5])
    for name in sorted(set(orig) & set(var)):
        ot, od, oh, osz = orig[name]; vt, vd, vh, vsz = var[name]
        part = next((e for e in EXPERTS if e in name), None)
        if part:
            want = TYPE_ID[spec.get(part, 'q4_0')]
            if vt != want or vd != od:
                problems.append('%s: type %d dims %s, expected type %d dims %s' % (name, vt, vd, want, od))
            if part in spec and vh == oh:
                problems.append('%s: data unchanged' % name)
            if part not in spec and vh != oh:
                problems.append('%s: data changed but not in the spec' % name)
            exp_bytes += vsz
        elif (vt, vd, vh) != (ot, od, oh):
            problems.append('%s: changed (type %d -> %d)' % (name, ot, vt))
    return problems, exp_bytes

def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(MOD, exist_ok=True)
    if os.path.exists(LOCK):
        age_h = (datetime.datetime.now().timestamp() - os.path.getmtime(LOCK)) / 3600
        if age_h < 3:
            raise SystemExit('lock exists (%.2f h old): %s' % (age_h, open(LOCK, encoding='utf-8', errors='replace').read()))
    with open(LOCK, 'w', encoding='utf-8') as f:
        f.write('who: session2 (research side session)\nwhat: exp_nr_quant part one: llama-perplexity KL runs and llama-quantize builds. NOT a timing run.\n'
                'start: %s\nexpected end: about 45 minutes later\n' % now())
    R = {'started': now(), 'env': {k: v for k, v in os.environ.items() if k.startswith(('LLAMA_', 'GGML_'))},
         'binaries_sha256': {'llama-perplexity (stock MSVC)': sha256_file(PPL), 'llama-quantize (official)': sha256_file(QNT),
                             'llama-quantize-impl.dll': sha256_file(os.path.join(os.path.dirname(QNT), 'llama-quantize-impl.dll')),
                             'llama.dll (official, used by llama-quantize)': sha256_file(os.path.join(os.path.dirname(QNT), 'llama.dll'))}}
    record({'step': 'start', 'env': R['env'], 'binaries_sha256': R['binaries_sha256'], 'time': now()})
    try:
        if run('N0', ppl_cmd(MODEL, False), 'base logits, original file, repack on (default)') != 0:
            raise SystemExit('N0 failed')
        R['N0_sha256'] = sha256_file(BASE)
        R['N0_matches_reference'] = R['N0_sha256'] == REF
        record({'step': 'N0_hash', 'sha256': R['N0_sha256'], 'matches_3a89c817': R['N0_matches_reference'], 'time': now()})
        if not R['N0_matches_reference']:
            raise SystemExit('N0 base is not the E2 reference; stopping by rule')
        run('N1', ppl_cmd(MODEL, True, ['--no-repack']), '--no-repack against the N0 base')
        R['N1'] = parse('N1')
        orig = tensor_table(MODEL)
        R['orig_expert_bytes'] = sum(v[3] for k, v in orig.items() if any(e in k for e in EXPERTS))
        R['variants'] = {}
        for v, spec in VARIANTS.items():
            path = os.path.join(MOD, 'SmallThinker-4B-A0.6B-Instruct.%s.gguf' % v)
            cmd = [QNT, '--allow-requantize', '--output-tensor-type', 'q6_k', '--token-embedding-type', 'q4_0']
            for t, q in spec.items():
                cmd += ['--tensor-type', '%s=%s' % (t, q)]
            cmd += [MODEL, path, 'Q4_0', '8']
            info = {'spec': spec}
            info['quantize_rc'] = run('build_' + v, cmd, 'build ' + v)
            if info['quantize_rc'] != 0:
                R['variants'][v] = info
                continue
            problems, eb = verify(orig, tensor_table(path), spec)
            info.update({'file_bytes': os.path.getsize(path), 'expert_bytes': eb, 'verify_problems': problems})
            record({'step': 'verify_' + v, 'problems': problems[:20], 'n_problems': len(problems), 'expert_bytes': eb, 'time': now()})
            if not problems:
                run(v, ppl_cmd(path, True), 'KL of %s against the N0 base' % v)
                info['kl'] = parse(v)
            R['variants'][v] = info
    finally:
        R['finished'] = now()
        json.dump(R, open(os.path.join(OUT, 'results.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
        if os.path.exists(LOCK) and 'exp_nr_quant' in open(LOCK, encoding='utf-8', errors='replace').read():
            os.remove(LOCK)
        record({'step': 'end', 'lock_removed': not os.path.exists(LOCK), 'time': now()})

if __name__ == '__main__':
    main()
