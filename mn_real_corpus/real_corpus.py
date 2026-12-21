"""MonTree corpus diagnostic: gold constituent function assignment, not semantic-role labeling."""
import argparse, collections, csv, hashlib, itertools, json, math, random, re, urllib.request
from pathlib import Path
from run import Ollama, save, dumps, digest

ROOT=Path(__file__).resolve().parent
TASKS={'pair':('subject','object'),'triple':('subject','object','complement')}
LABELS={'SBJ':'subject','OBJ':'object','CMP':'complement','PRD':'predicate'}
GENRES=('literary','newspaper','official','scientific')
SEED=620137
BUDGETS=(8,32,128)
def norm(s):return ' '.join(s.casefold().split())
def tagparts(tag):return set(tag.upper().split('-'))
def role(tag):
    z=[v for k,v in LABELS.items() if k in tagparts(tag)]
    return z[0] if len(z)==1 else None
def parse_ptb(raw):
    # Penn Treebank notation, including unlabeled outer parentheses.
    raw='\n'.join(x for x in raw.splitlines() if not x.lstrip().startswith(('#',';;')))
    tokens=re.findall(r'\(|\)|[^\s()]+',raw)
    i=0
    def node():
        nonlocal i
        if tokens[i]!='(':raise ValueError(f'Expected open bracket at token {i}')
        i+=1
        if i>=len(tokens):raise ValueError('Unclosed tree')
        label=''
        if tokens[i] not in ('(',')'):label=tokens[i];i+=1
        children=[]
        while i<len(tokens) and tokens[i]!=')':
            if tokens[i]=='(':children.append(node())
            else:children.append(tokens[i]);i+=1
        if i>=len(tokens):raise ValueError('Unclosed tree')
        i+=1
        return (label,children)
    out=[]
    while i<len(tokens):
        if tokens[i]!='(':raise ValueError(f'Unexpected top-level token {tokens[i]!r} at token {i}; send parser error and first 20 lines of file')
        out.append(node())
    return out
def leaves(n):
    if isinstance(n,str):return [n]
    if n[0]=='-NONE-':return []
    return [w for c in n[1] for w in leaves(c)]
def walk(n):
    if isinstance(n,str):return
    yield n
    for c in n[1]:
        if not isinstance(c,str):yield from walk(c)
def text(n):return ' '.join(leaves(n))
def root_clause(n):return n[0].split('-')[0].upper() in {'S','S1','S2','SBAR','SQ','CP'}
def extract(tree,task,genre,root_id):
    # Direct siblings only. Ambiguous duplicate role annotations are excluded.
    roles=TASKS[task]
    for j,n in enumerate(walk(tree)):
        if not root_clause(n):continue
        words=leaves(n)
        if not 3<=len(words)<=60:continue
        if not re.search('[А-Яа-яЁёӨөҮү]', ' '.join(words)):continue
        items=[(role(c[0]),text(c)) for c in n[1] if not isinstance(c,str)]
        count=collections.Counter(k for k,v in items if v)
        if any(count[k]!=1 for k in (*roles,'predicate')):continue
        cand=[(k,v) for k,v in items if k in roles and v]
        pred=next(v for k,v in items if k=='predicate' and v)
        if len({norm(v) for k,v in cand})!=len(roles):continue
        if any(len(v.split())>18 for k,v in cand):continue
        spans=dict(zip('ABC',[v for k,v in cand]))
        gold={k:i for i,(k,v) in zip('ABC',cand)}
        assert set(gold)==set(roles) and len(set(gold.values()))==len(roles)
        yield {'id':f'{root_id}:{j}:{task}','genre':genre,'root_id':root_id,'order':'-'.join(k for k,v in cand),'input':{'sentence':' '.join(words),'predicate':pred,'candidate_spans':spans},'gold':gold}

def load_corpus(data):
    files=sorted(data.rglob('*.tbf'))+sorted(data.rglob('*.TBF'))
    if not files:raise SystemExit('No .tbf files found. Extract MonTree version 3 into --data directory (including all four genres).')
    buckets={k:[] for k in TASKS};info=[];seen_roots=set();seen={k:set() for k in TASKS}
    for f in files:
        matches=[g for g in GENRES if g in f.name.lower()]
        if len(matches)!=1:raise SystemExit(f'Cannot identify genre from filename {f.name!r}; keep original MonTree filenames')
        genre=matches[0];raw=f.read_bytes()
        try:trees=parse_ptb(raw.decode('utf-8-sig'))
        except Exception as e:raise SystemExit(f'PTB parse error in {f}: {e}') from e
        cnt=collections.Counter();tags=collections.Counter()
        for i,tree in enumerate(trees):
            tags.update(n[0] for n in walk(tree))
            alltext=norm(text(tree))
            if not alltext or alltext in seen_roots:cnt['duplicate_root']+=1;continue
            seen_roots.add(alltext)
            # At most one clause per source tree per task, avoids over-representing complex trees.
            for task in TASKS:
                for r in extract(tree,task,genre,f'{genre}:{hashlib.sha256(raw).hexdigest()[:12]}:{i}'):
                    key=norm(r['input']['sentence'])
                    if key in seen[task]:continue
                    seen[task].add(key);buckets[task].append(r);cnt[task]+=1;break
        info.append({'file':f.name,'genre':genre,'sha256':hashlib.sha256(raw).hexdigest(),'trees':len(trees),'counts':dict(cnt),'most_common_tags':tags.most_common(30)})
    return buckets,info

class Memory:
    def __init__(self,roles,mode):
        self.roles=roles;self.mode=mode;self.count=collections.Counter();self.total=collections.Counter();self.vocab=collections.defaultdict(set)
    def features(self,i,v):
        vals=[]
        if self.mode in ('position','combined'):vals.append(('position',i))
        if self.mode in ('suffix','combined'):
            word=v.casefold().split()[-1]
            vals.append(('last_char',word[-1]))
        return vals
    def update(self,row):
        for k,i in row['gold'].items():
            for f,v in self.features(i,row['input']['candidate_spans'][i]):
                self.count[k,f,v]+=1;self.total[k,f]+=1;self.vocab[f].add(v)
    def predict(self,row):
        spans=row['input']['candidate_spans']
        ranked=[]
        for perm in itertools.permutations(spans):
            sc=sum(math.log((self.count[k,f,v]+1)/(self.total[k,f]+len(self.vocab[f])+1)) for k,i in zip(self.roles,perm) for f,v in self.features(i,spans[i]))
            ranked.append((sc,perm))
        ranked.sort(key=lambda v:(-v[0],v[1]))
        return dict(zip(self.roles,ranked[0][1])),ranked[0][0]-ranked[1][0]

def train(roles,mode,rows):
    m=Memory(roles,mode)
    for r in rows:m.update(r)
    return m
def split(rows,genre):
    a=[r for r in rows if r['genre']!=genre];b=[r for r in rows if r['genre']==genre]
    rng=random.Random(SEED+GENRES.index(genre));rng.shuffle(a);rng.shuffle(b)
    assert not {r['root_id'] for r in a}&{r['root_id'] for r in b}
    assert not {norm(r['input']['sentence']) for r in a}&{norm(r['input']['sentence']) for r in b}
    return a,b
def aggregate(rows,preds,roles):
    n=len(rows);good=[int(p==r['gold']) for p,r in zip(preds,rows)]
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[r['order']].append(i)
    return {'n':n,'exact':sum(good),'valid':sum(bool(p) for p in preds),'role_correct':{k:sum(p.get(k)==r['gold'][k] for p,r in zip(preds,rows)) for k in roles},'orders':{k:{'n':len(ii),'exact':sum(good[i] for i in ii)} for k,ii in groups.items()}}
def evaluate_offline(rows,task):
    roles=TASKS[task];out={}
    for g in GENRES:
        a,b=split(rows,g)
        if not b or len(a)<32:continue
        arms={}
        for mode in ('position','suffix','combined'):
            for k in BUDGETS:
                if len(a)<k:continue
                m=train(roles,mode,a[:k]);pred=[m.predict(r)[0] for r in b]
                arms[f'{mode}_{k}']=aggregate(b,pred,roles)
        out[g]={'available_train':len(a),'test':len(b),'train_ids':{k:[r['id'] for r in a[:k]] for k in BUDGETS if len(a)>=k},'arms':arms}
        print(f'OFFLINE {task} | {g} (n={len(b)}): '+' | '.join(f'{k}={v["exact"]}/{v["n"]}' for k,v in arms.items()),flush=True)
    return out
def llm_predict(api,row,roles,mem=None):
    ids=list(row['input']['candidate_spans'])
    schema={'type':'object','properties':{k:{'type':'string','enum':ids} for k in roles},'required':list(roles),'additionalProperties':False}
    sys='Assign the grammatical functions of the provided candidate phrases in a Mongolian clause. Subject = өгүүлэгдэхүүн, direct object = шууд тусагдахуун, complement = шууд бус тусагдахуун (not necessarily a semantic recipient). Candidate IDs follow surface order; use each exactly once. The predicate is supplied. Return only JSON.'
    user={'input':row['input'],'requested_functions':list(roles)}
    if mem:user['memory']=mem
    p,m=api.request(sys,user,schema,128)
    valid=isinstance(p,dict) and set(p)==set(roles) and all(isinstance(v,str) and v in ids for v in p.values()) and len(set(p.values()))==len(roles)
    return (p if valid else {}),m
def llm_run(api,task,a,b,path):
    roles=TASKS[task];first=a[:8];last=a[:32];rows=b[:40]
    m0=train(roles,'combined',first);m1=train(roles,'combined',last)
    demo=lambda rs:[{'input':r['input'],'correction':r['gold']} for r in rs]
    arms=['qwen_no_memory','episodic_8','episodic_32','hybrid_8','hybrid_32','structured_8','structured_32']
    def advice(m,r):
        p,gap=m.predict(r)
        return {'structured_candidate':p,'uncalibrated_score_gap':round(gap,5),'instruction':'This is a learned proposal, not gold. Verify it against the clause.'}
    e=[];save(path/'split.json',{'task':task,'train':last,'test':rows})
    for j,r in enumerate(rows):
        rec={'id':r['id'],'genre':r['genre'],'order':r['order'],'gold':r['gold'],'arms':{}}
        mems=[None,{'examples':demo(first)},{'examples':demo(last)},advice(m0,r),advice(m1,r)]
        for arm,mem in zip(arms,mems):
            p,m=llm_predict(api,r,roles,mem);rec['arms'][arm]={'prediction':p,'correct':int(p==r['gold']),'metrics':m}
        for arm,model in zip(arms[5:],(m0,m1)):
            p,_=model.predict(r);rec['arms'][arm]={'prediction':p,'correct':int(p==r['gold']),'metrics':{}}
        e.append(rec);save(path/'evaluation.json',e)
        print(f'LIVE {j+1}/{len(rows)} | '+' | '.join(f"{k}={sum(x['arms'][k]['correct'] for x in e)}" for k in arms),flush=True)
    result={k:aggregate(rows,[x['arms'][k]['prediction'] for x in e],roles) for k in arms}
    for k in arms:
        result[k]['prompt_tokens']=sum(x['arms'][k]['metrics'].get('prompt_tokens') or 0 for x in e)
        result[k]['logical_calls']=len(rows) if k in arms[:5] else 0
    paired={}
    for x,y in [('hybrid_32','hybrid_8'),('episodic_32','episodic_8'),('structured_32','structured_8'),('hybrid_32','episodic_32'),('hybrid_32','structured_32'),('hybrid_32','qwen_no_memory')]:
        a1=[r['arms'][x]['correct'] for r in e];b1=[r['arms'][y]['correct'] for r in e]
        paired[x+'_vs_'+y]={'repaired':sum(i>j for i,j in zip(a1,b1)),'regressed':sum(i<j for i,j in zip(a1,b1)),'delta_pp':100*(sum(a1)-sum(b1))/len(e)}
    summary={'task':task,'heldout_genre':rows[0]['genre'],'results':result,'paired':paired,'actual_calls_this_run':api.actual,'cache_hits_this_run':api.cached}
    save(path/'summary.json',summary)
    print('FINAL',json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--mode',choices=['offline','pilot'],default='offline')
    p.add_argument('--task',choices=['auto','pair','triple'],default='auto');p.add_argument('--model',default='qwen3:4b');p.add_argument('--ollama',default='http://127.0.0.1:11434');p.add_argument('--run-tag',default='default')
    args=p.parse_args()
    buckets,info=load_corpus(args.data)
    fingerprint=digest(dumps(info));out=ROOT/'runs'/('corpus-'+fingerprint[:12]);out.mkdir(parents=True,exist_ok=True)
    save(out/'source_manifest.json',{'dataset':'MonTree v3, DOI 10.17632/7xpzh9fv8f.3','files':info})
    if {x['genre'] for x in info}!=set(GENRES):raise SystemExit('Expected all four MonTree genres; see source_manifest.json')
    counts={k:{g:sum(r['genre']==g for r in rr) for g in GENRES} for k,rr in buckets.items()}
    print('CORPUS PREFLIGHT:',json.dumps(counts),flush=True)
    save(out/'extraction_counts.json',counts)
    for k,rr in buckets.items():
        save(out/f'{k}_cases.json',rr)
        with (out/f'{k}_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['id','genre','clause','predicate','candidate_spans','gold'])
            for r in rr:w.writerow([r['id'],r['genre'],r['input']['sentence'],r['input']['predicate'],dumps(r['input']['candidate_spans']),dumps(r['gold'])])
    offline={k:evaluate_offline(rr,k) for k,rr in buckets.items()}
    save(out/'offline_summary.json',offline);print('OFFLINE COMPLETE:',out,flush=True)
    if args.mode=='offline':return
    # Choose the most frequent eligible held-out genre using counts, never accuracy.
    def short_source(r):return len(r['input']['sentence'].split())<=24 and all(len(v.split())<=8 for v in r['input']['candidate_spans'].values())
    def eligible(task):return [g for g in GENRES if counts[task][g]>=40 and sum(r['genre']!=g and short_source(r) for r in buckets[task])>=32]
    task=args.task
    if task=='auto':task='triple' if eligible('triple') else 'pair'
    if not eligible(task):raise SystemExit(f'No eligible 40-test/32-feedback split for {task}. Send extraction_counts.json and source_manifest.json.')
    g=max(eligible(task),key=lambda g:counts[task][g]);a,b=split(buckets[task],g);a=[r for r in a if short_source(r)]
    with urllib.request.urlopen(args.ollama.rstrip('/')+'/api/tags',timeout=15) as resp:models=json.load(resp)['models']
    model=next((m for m in models if args.model in (m.get('name'),m.get('model'))),None)
    if model is None:raise SystemExit(f'Model not installed: {args.model}')
    manifest={'source_hash':fingerprint,'task':task,'genre':g,'model':args.model,'model_digest':model.get('digest'),'url':args.ollama,'run_tag':args.run_tag,'code_hash':digest(''.join((ROOT/f).read_text() for f in ('real_corpus.py','run.py','benchmark.py')))}
    path=out/('llm-'+digest(dumps(manifest))[:12]);path.mkdir(exist_ok=True);save(path/'manifest.json',manifest)
    print(f'LIVE PREPARATION task={task} heldout={g} feedback=8->32 test=40; {path}',flush=True)
    llm_run(Ollama(args.ollama,args.model,path),task,a,b,path)
if __name__=='__main__':main()
