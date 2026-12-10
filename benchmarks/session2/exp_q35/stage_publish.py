"""Copy exp_q35 into the public repository (benchmarks/session2/exp_q35), scrubbing local paths. Withheld: counts3.json (token
counts), keep3_*.txt (the timed lists include the AutoMapper source), noam/counts3.json. usage: stage_publish.py REPO_DIR"""
import os, re, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DST = os.path.join(sys.argv[1], 'benchmarks', 'session2', 'exp_q35')
HOME = os.path.expanduser('~')
SCRIPTS = ['README.md', 'analyze_chat.py', 'apply_patch_q35.py', 'apply_patch_q35_mtp.py', 'build_keep_q35.py', 'build_prunedq.ps1',
           'chat_bench.py', 'chat_cfg.json', 'chat_ctrl.json', 'chat_once.py', 'cover_chat.py', 'gguf_add_pruned_head_q35.py', 'kld_q35.py',
           'prompts_chat.txt', 'serve.sh', 'spec_q35.json', 'speed_ab_s2.py', 'run_timing.sh', 'run_quality.sh', 'run_quality2.sh',
           'run_quality3.sh', 'stage_publish.py', 'vocab_same.py', 'llama-b13024-pruned-head-qwen35.patch', 'chat_4b_p122.json', 'run_4b_p122.sh', 'scores.py']
DATA = ['chat_runs.jsonl', 'chat_ctrl_runs.jsonl', 'chat_summary_chat20261210T095751.md', 'cover_chat_result.txt', 'kld_q35.jsonl',
        'kld_q35_failed_launch_1018.jsonl', 'q35_launches.jsonl', 'report_q35.md', 'run_timing_stdout.txt', 'run_quality_stdout.txt',
        'run_quality3_stdout.txt', 'run_4b_p122_stdout.txt', 'chat_summary_chat20261210T121819.md', 'scores_30q.md', 'ratios_chat20261210T121819.txt']
def scrub(t):
    for a, b in ((ROOT, '<project>'), (ROOT.replace('\\', '/'), '<project>'), (HOME, '<home>'), (HOME.replace('\\', '/'), '<home>'),
                 ('/c/Users/' + os.path.basename(HOME), '<home>'), ('\\\\'.join(ROOT.split('\\')), '<project>')):
        t = t.replace(a, b)
    t = re.sub(r'(?i)c:[\\/]+users[\\/]+' + re.escape(os.path.basename(HOME)), '<home>', t)
    return t
os.makedirs(DST, exist_ok=True); n = 0
for f in SCRIPTS + DATA:
    src = os.path.join(HERE, f)
    if not os.path.exists(src): print('missing', f); continue
    t = open(src, encoding='utf-8', errors='strict').read()
    if f == 'build_prunedq.ps1':   # publish the version these runs used (v2): drop the later exp_targets patch steps
        t = '\n'.join(l for l in t.split('\n') if 'exp_targets' not in l and 'apply_patch_qwen2.py failed' not in l)
    open(os.path.join(DST, f), 'w', encoding='utf-8', newline='').write(scrub(t)); n += 1
for sub, pat in (('noam', r'keep3_\d+\.txt$'), ('chatlogs', r'\.log$')):
    os.makedirs(os.path.join(DST, sub), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(HERE, sub))):
        if re.search(pat, f):
            t = open(os.path.join(HERE, sub, f), encoding='utf-8', errors='replace').read()
            open(os.path.join(DST, sub, f), 'w', encoding='utf-8', newline='').write(scrub(t)); n += 1
os.makedirs(os.path.join(DST, 'pilot_logs'), exist_ok=True)
for f in sorted(os.listdir(HERE)):
    if f.startswith('srv_') and f.endswith('.log'):
        t = open(os.path.join(HERE, f), encoding='utf-8', errors='replace').read()
        open(os.path.join(DST, 'pilot_logs', f), 'w', encoding='utf-8', newline='').write(scrub(t)); n += 1
src_txt = open(os.path.join(ROOT, 'models', 'qwen35_mtp', 'SOURCES.txt'), encoding='utf-8').read()
open(os.path.join(DST, 'SOURCES.md'), 'w', encoding='utf-8').write('# Model files of exp_q35\n\n```\n' + scrub(src_txt) + '```\n'); n += 1
print('staged', n, 'files into', DST)
