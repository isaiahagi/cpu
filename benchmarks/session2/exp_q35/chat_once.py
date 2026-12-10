"""Send one chat request to a running llama-server and print the reply and the server's own timings.
usage: chat_once.py PORT "user message" [max_tokens] [--think]"""
import json, sys, time, urllib.request
port, msg = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3].isdigit() else 400
think = '--think' in sys.argv
body = {'messages': [{'role': 'user', 'content': msg}], 'max_tokens': n, 'temperature': 0, 'seed': 1,
        'chat_template_kwargs': {'enable_thinking': think}}
req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
t0 = time.time(); r = json.load(urllib.request.urlopen(req, timeout=600)); wall = time.time() - t0
txt = r['choices'][0]['message'].get('content') or ''
print('REPLY:', txt[:1500].replace('\r', ''))
t = r.get('timings', {})
print(json.dumps({k: t.get(k) for k in ('prompt_n', 'predicted_n', 'predicted_ms', 'predicted_per_second', 'draft_n', 'draft_n_accepted')}), f'wall {wall:.2f}s', 'finish', r['choices'][0].get('finish_reason'))
