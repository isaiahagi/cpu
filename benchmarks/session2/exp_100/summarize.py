import json,sys
rows=[json.loads(l) for l in open(sys.argv[1],encoding='utf-8')]
from collections import defaultdict
c=defaultdict(list)
for r in rows: c[(r['model'],r['n'])].append(r)
for k,v in sorted(c.items()):
    x=[r['combined_tps'] for r in v]; p=[r['per_request_tps_mean'] for r in v]
    print(k, 'combined', [round(a,1) for a in x], 'mean', round(sum(x)/len(x),1), 'per_request', round(sum(p)/len(p),1), 'load', [r['cpu_load_before'] for r in v], 'reaches100', min(x)>=100)
    a=v[0]['answers']
    print('   cut', sum(q['finish']=='length' for q in a), 'empty content', sum(not q['text'] for q in a), 'draft', sum(q['draft_n'] for q in a))
for m in ('smallthinker','lfm25_8b'):
    r=[r for r in rows if r['model']==m][0]
    for q in r['answers'][:3]:
        t=q['text'] or q['reasoning']
        print('---',m,q['prompt']); print(t[:420].replace('\n',' | '))
