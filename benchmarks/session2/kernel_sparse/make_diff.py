"""Write sparse_up.diff: the patched copy against the pristine b13024 source, paths relative to the source root (git apply -p1).
usage (from the project root): make_diff.py
Then checks, without changing any file: the diff applies to the pristine tree, and reverses cleanly on the patched copy."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
PRISTINE = 'tools/src/llama.cpp-b13024'
COPY = 'session2/kernel_sparse/src/llama.cpp-b13024-sparse'
FILES = ['src/llama-graph.cpp', 'src/llama-graph.h', 'src/llama-model-loader.cpp', 'src/llama-model-loader.h', 'src/models/smallthinker.cpp']
OUT = os.path.join(HERE, 'sparse_up.diff')

parts = []
for rel in FILES:
    a, b = f'{PRISTINE}/{rel}', f'{COPY}/{rel}'
    r = subprocess.run(['git', 'diff', '--no-index', '--no-color', '--text', '--', a, b], cwd=ROOT, capture_output=True)
    if r.returncode not in (0, 1):
        sys.exit(r.stderr.decode(errors='replace'))
    if r.returncode == 0:
        sys.exit(f'{rel}: no change')
    t = r.stdout.decode('utf-8')
    t = t.replace(f'a/{a}', f'a/{rel}').replace(f'b/{b}', f'b/{rel}')
    parts.append(t)
with open(OUT, 'w', encoding='utf-8', newline='') as f:
    f.write(''.join(parts))
print('wrote', os.path.relpath(OUT, ROOT), os.path.getsize(OUT), 'bytes')

for cwd, extra, what in ((PRISTINE, [], 'applies to the pristine source'), (COPY, ['-R'], 'reverses on the patched copy')):
    r = subprocess.run(['git', 'apply', '--check', '-p1', *extra, OUT], cwd=os.path.join(ROOT, cwd), capture_output=True, text=True)
    print(('OK   ' if r.returncode == 0 else 'FAIL ') + what, r.stderr.strip())
