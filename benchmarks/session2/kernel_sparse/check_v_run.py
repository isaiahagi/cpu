"""Check V: run llama-completion 8 tokens at -lv 5 in modes 0-3 under a 'NOT a timing run' lock. usage: python -I vcheck_run.py PROJECT_ROOT"""
import datetime, hashlib, json, os, re, subprocess, sys
ROOT = sys.argv[1]
os.chdir(ROOT)
LOCK = 'TIMING_LOCK.txt'
OUT = 'session2/kernel_sparse/out_check'
BIN = 'session2/kernel_sparse/build/bin/llama-completion.exe'
BELOW_NORMAL = 0x00004000
if os.path.exists(LOCK):
    print('lock exists, not starting:'); print(open(LOCK, encoding='utf-8', errors='replace').read()); sys.exit(2)
start = datetime.datetime.now()
with open(LOCK, 'w', encoding='utf-8', newline='\n') as f:
    f.write('who: session2\nwhat: kernel_sparse check V, 4 x llama-completion 8 tokens (log lines only). NOT a timing run.\n'
            'start: %s\nexpected end: %s\n' % (start.strftime('%Y-%m-%d %H:%M:%S'), (start + datetime.timedelta(minutes=3)).strftime('%Y-%m-%d %H:%M:%S')))
os.makedirs(OUT, exist_ok=True)
meta = {'started': start.isoformat(timespec='seconds'), 'binary_sha256': hashlib.sha256(open(BIN, 'rb').read()).hexdigest(),
        'env_LLAMA_GGML': {k: v for k, v in os.environ.items() if k.startswith(('LLAMA_', 'GGML_'))}, 'steps': []}
pat = re.compile(r'llama_sparse_up_mode:[^\n]*|build_moe_ffn:[^\n]*')
try:
    for mode in (0, 1, 2, 3):
        cmd = [BIN, '-m', 'models/SmallThinker-4B-A0.6B-Instruct.Q4_0.gguf', '-f', 'session2/kernel_sparse/prompt.txt', '-n', '8', '--temp', '0',
               '--seed', '42', '--ignore-eos', '-no-cnv', '--no-display-prompt', '-c', '4096', '-t', '8', '-lv', '5']
        env = dict(os.environ); env['LLAMA_SPARSE_UP'] = str(mode)
        name = 'V%d' % mode
        with open(os.path.join(OUT, name + '.out'), 'wb') as fo, open(os.path.join(OUT, name + '.log'), 'wb') as fe:
            fe.write(('# step %s, LLAMA_SPARSE_UP=%d, cmd: %s\n' % (name, mode, ' '.join(cmd))).encode())
            fe.flush()
            r = subprocess.run([os.path.abspath(BIN)] + cmd[1:], env=env, stdout=fo, stderr=fe, creationflags=BELOW_NORMAL)
        log = open(os.path.join(OUT, name + '.log'), encoding='utf-8', errors='replace').read()
        lines = pat.findall(log)
        step = {'step': name, 'mode': mode, 'cmd': cmd, 'rc': r.returncode, 'finished': datetime.datetime.now().isoformat(timespec='seconds'), 'lines': lines}
        meta['steps'].append(step)
        print(name, 'rc', r.returncode, flush=True)
        for l in lines:
            print('   ', l, flush=True)
finally:
    with open(os.path.join(OUT, 'meta.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(meta, f, indent=1)
    txt = open(LOCK, encoding='utf-8').read() if os.path.exists(LOCK) else ''
    if 'who: session2' in txt:
        os.remove(LOCK)
    print('lock removed', datetime.datetime.now().strftime('%H:%M:%S'))
