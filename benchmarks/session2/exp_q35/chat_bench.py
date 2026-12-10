"""exp_q35 chat speed run: real llama-server chats, timed by the server itself (timings.predicted_per_second).
For each round (seeded shuffled config order), each config: start llama-server, send every prompt once (greedy, max_tokens fixed),
record speed, draft counts and the reply, stop the server. LLAMA_ARG_SPEC_TYPE is removed from the server's environment so
"plain" means no speculation at all; MTP configs pass --spec-type draft-mtp explicitly.
usage: chat_bench.py CONFIG.json OUT.jsonl"""
import json, os, random, subprocess, sys, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
cfg = json.load(open(sys.argv[1], encoding='utf-8')); out = sys.argv[2]
prompts = [l.strip() for l in open(os.path.join(HERE, cfg['prompts']), encoding='utf-8') if l.strip()]
run_id = 'chat' + time.strftime('%Y%m%dT%H%M%S')

def load_pct():
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-Command', '(Get-CimInstance Win32_Processor).LoadPercentage'], capture_output=True, text=True, timeout=30)
        return int(r.stdout.strip().split()[0])
    except Exception: return None

def wait_ready(port, proc):
    for _ in range(240):
        if proc.poll() is not None: return False
        try:
            if b'"ok"' in urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read(): return True
        except Exception: pass
        time.sleep(0.5)
    return False

rng = random.Random(cfg['seed'])
with open(out, 'a', encoding='utf-8') as fo:
    for rnd in range(cfg['rounds']):
        order = list(cfg['configs']); rng.shuffle(order)
        for c in order:
            env = {k: v for k, v in os.environ.items() if k != 'LLAMA_ARG_SPEC_TYPE'}
            env.update(c.get('env', {}))
            port = cfg['port']; t = str(c.get('threads', cfg['threads']))
            cmd = [os.path.join(ROOT, c['server']), '-m', os.path.join(ROOT, c['model']), '--port', str(port), '-t', t, '-tb', t, '-td', t,
                   '-c', '4096', '-np', '1', '--no-webui'] + c.get('args', [])
            log = open(os.path.join(HERE, 'chatlogs', f"{run_id}_r{rnd}_{c['id']}.log"), 'w', encoding='utf-8')
            proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                if not wait_ready(port, proc): raise SystemExit(f"server failed: {c['id']}")
                ps = prompts[:c.get('n_prompts', len(prompts))]
                for i, p in enumerate(ps):
                    ld = load_pct()
                    body = {'messages': [{'role': 'user', 'content': p}], 'max_tokens': cfg['max_tokens'], 'temperature': 0, 'seed': 1,
                            'chat_template_kwargs': {'enable_thinking': False}}
                    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
                    r = json.load(urllib.request.urlopen(req, timeout=1200)); tm = r.get('timings', {})
                    rec = {'run': run_id, 'round': rnd, 'config': c['id'], 'prompt': i, 'load_before': ld,
                           'tps': tm.get('predicted_per_second'), 'n': tm.get('predicted_n'), 'ms': tm.get('predicted_ms'),
                           'prompt_n': tm.get('prompt_n'), 'draft_n': tm.get('draft_n'), 'draft_acc': tm.get('draft_n_accepted'),
                           'finish': r['choices'][0].get('finish_reason'), 'reply': r['choices'][0]['message'].get('content')}
                    fo.write(json.dumps(rec, ensure_ascii=False) + '\n'); fo.flush()
                    print(rnd, c['id'], i, round(rec['tps'], 2), flush=True)
            finally:
                proc.terminate()
                try: proc.wait(timeout=20)
                except Exception: proc.kill()
                log.close(); time.sleep(2)
print('done', run_id)
