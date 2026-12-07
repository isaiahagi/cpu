import json,re,difflib,sys
from pathlib import Path
from collections import defaultdict
here=Path(sys.argv[1]); S=(here/'confirm.py').read_text(encoding='utf-8'); ns={'__file__':str(here/'confirm.py')}; exec(S[:S.rindex('\nmain()')],ns)
tasks=ns['build_tasks'](); F=ns['FENCE']; norm=ns['norm']
rows=[json.loads(l) for l in open(here/'confirm'/'results.jsonl',encoding='utf-8')]
c=defaultdict(list)
for r in rows: c[(r['model'],r['task'],r['setting'])].append(r)
print('rows',len(rows),'unique',len({(r['model'],r['setting'],r['block'],r['task']) for r in rows}))
for k,v in sorted(c.items()):
    v.sort(key=lambda r:r['block'])
    print(k,'tps',[round(r['tps'],1) for r in v],'correct',sum(r['correct'] for r in v),'/',len(v),'same_text',len({r['text'] for r in v}),'acc',[f"{r['accepted']}/{r['draft_n']}" for r in v][:1],'ptok',v[0]['prompt_tokens'],'prompt_s',round(v[0]['prompt_ms']/1000,1),'total_s',round(sum((r['prompt_ms']+r['predicted_ms'])/1000 for r in v)/len(v),1),'finish',{r['finish'] for r in v})
print('loads',sorted({r['load'] for r in rows},key=lambda x:int(x or 0)))
print('--- greedy text same with and without speculation')
for m in ns['MODELS']:
    for t in tasks:
        a=c.get((m,t,'none'));b=c.get((m,t,'ngram'))
        if a and b: print(m,t,a[0]['text']==b[0]['text'])
print('--- wrong outputs (speculation off)')
for (m,t,s),v in sorted(c.items()):
    if s!='none' or v[0]['correct']: continue
    x=v[0]['text']; mm=re.search(F+r'[a-z]*\n(.*?)(\n'+F+r'|\Z)',x,re.S)
    got=norm(mm.group(1) if mm else x).splitlines(); exp=norm(tasks[t][1]).splitlines()
    d=[l for l in difflib.unified_diff(exp,got,lineterm='',n=0) if l[:1] in '+-' and l[:3] not in('+++','---')]
    print(f'## {m} {t}: expected {len(exp)} lines, got {len(got)}, -{sum(l[0]=="-" for l in d)} +{sum(l[0]=="+" for l in d)}, blocks={x.count(F)//2}')
    for l in d[:8]: print('   ',l[:130])