import argparse, collections as C, random, math, re, hashlib
from pathlib import Path
from real_corpus import parse_ptb, GENRES, norm, tagparts
from run import Ollama, save
LABELS=('SBJ','OBJ','CMP','PRD','ADV','ADJ')
def extract(data):
 rows=[];seen=set();counts={}
 for f in sorted(data.rglob('*.tbf')):
  g=next(g for g in GENRES if g in f.name.lower()); trees=parse_ptb(f.read_text(encoding='utf-8-sig'));counts[g]={'trees':len(trees),'labels':C.Counter()}
  for i,t in enumerate(trees):
   words=[]; spans=[]
   def visit(n):
    if isinstance(n,str):words.append(n);return
    a=len(words)
    for c in n[1]:visit(c)
    b=len(words); labs=set(LABELS)&tagparts(n[0])
    if len(labs)==1 and b>a:spans.append((a,b,next(iter(labs))))
   visit(t); key=norm(' '.join(words))
   if key in seen:continue
   seen.add(key); by=C.defaultdict(set)
   for a,b,l in spans:by[a,b].add(l)
   for (a,b),ls in sorted(by.items()):
    if len(ls)!=1 or b-a>24 or not re.search('[А-Яа-яЁёӨөҮү]',' '.join(words[a:b])):continue
    l=next(iter(ls));counts[g]['labels'][l]+=1
    rows.append(dict(id=f'{g}:{i}:{a}:{b}',genre=g,root=f'{g}:{i}',words=words,a=a,b=b,gold=l))
 return rows,counts

def features(r,mode):
 w=r['words'];a,b=r['a'],r['b'];p=w[a:b];last=p[-1].casefold();out=[]
 if mode in ('position','combined'):out += [('position',str(min(4,5*a//len(w)))),('length',str(min(5,b-a))),('end',str(b==len(w) or all(not x.isalnum() for x in w[b:])))]
 if mode in ('suffix','combined'):out += [('suffix'+str(k),last[-k:]) for k in (1,2,3)]
 return out
class Learner:
 def __init__(self,mode,rows):
  self.mode=mode;self.c=C.Counter();self.n=C.Counter();self.v=C.defaultdict(set)
  for r in rows:
   for k,v in features(r,mode):self.c[r['gold'],k,v]+=1;self.n[r['gold'],k]+=1;self.v[k].add(v)
 def predict(self,r):
  fs=features(r,self.mode);scores={l:sum(math.log((self.c[l,k,v]+1)/(self.n[l,k]+len(self.v[k])+1)) for k,v in fs) for l in LABELS};return max(LABELS,key=scores.get)
def metrics(rows,p):
 cm={l:{k:0 for k in (*LABELS,'INVALID')} for l in LABELS}
 for r,v in zip(rows,p):cm[r['gold']][v if v in LABELS else 'INVALID']+=1
 recall=[];f1=[]
 for l in LABELS:
  tp=cm[l][l];n=sum(cm[l].values());pred=sum(cm[k][l] for k in LABELS)
  if n:recall.append(tp/n);f1.append(2*tp/(n+pred))
 return dict(n=len(rows),accuracy=sum(r['gold']==v for r,v in zip(rows,p))/len(rows),balanced=sum(recall)/len(recall),macro_f1=sum(f1)/len(f1),confusion=cm)
def sample(rows,k,seed):
 rng=random.Random(seed);out=[]
 for l in LABELS:
  a=[r for r in rows if r['gold']==l];rng.shuffle(a);out+=a[:k]
 return out

def public(r):return {'sentence':' '.join(r['words']),'target':' '.join(r['words'][r['a']:r['b']]),'token_span':[r['a'],r['b']]}
def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--mode',choices=['offline','pilot'],default='offline');p.add_argument('--model',default='qwen3:4b');a=p.parse_args();rows,counts=extract(a.data);assert rows and len(counts)==4
 path=Path('runs')/('v2-'+a.mode);path.mkdir(parents=True,exist_ok=True);save(path/'extraction_counts.json',counts);print('CORPUS',counts,flush=True);out={};records=[]
 api=Ollama('http://127.0.0.1:11434',a.model,path) if a.mode=='pilot' else None
 for g in GENRES:
  train=[r for r in rows if r['genre']!=g];test=[r for r in rows if r['genre']==g];assert not {r['root'] for r in train}&{r['root'] for r in test};out[g]={}
  if api:
   test=sample(test,5,91); small=sample(train,1,71);large=sample(train,4,71);m0=Learner('combined',small);m1=Learner('combined',large);arms={k:[] for k in ['qwen','episodic_6','episodic_24','hybrid_6','hybrid_24','structured_6','structured_24']}
   for r in test:
    for k in arms:
     if k.startswith('structured'):v=(m0 if k.endswith('_6') else m1).predict(r)
     else:
      u=public(r)
      if k.startswith('episodic'):u['examples']=[dict(public(x),label=x['gold']) for x in (small if k.endswith('_6') else large)]
      if k.startswith('hybrid'):u['learned_prediction']=(m0 if k.endswith('_6') else m1).predict(r)
      o,_=api.request('Classify the marked Mongolian constituent. SBJ subject, OBJ direct object, CMP complement, PRD predicate, ADV adverbial, ADJ attributive modifier. Return JSON label.',u,{'type':'object','properties':{'label':{'type':'string','enum':list(LABELS)}},'required':['label'],'additionalProperties':False},64);v=o.get('label') if isinstance(o,dict) else None
     arms[k].append(v);records.append({'id':r['id'],'gold':r['gold'],'arm':k,'prediction':v})
   out[g]={k:metrics(test,v) for k,v in arms.items()}
  else:
   majority=C.Counter(r['gold'] for r in train).most_common(1)[0][0];out[g]['majority']=metrics(test,[majority]*len(test))
   for seed in (71,72,73):
    for k in (1,4,16,64):
     tr=sample(train,k,seed)
     for mode in ('position','suffix','combined'):
      m=Learner(mode,tr);out[g][f'{mode}_{k*6}_seed{seed}']=metrics(test,[m.predict(r) for r in test])
  print(g,'n=',len(test),' | '.join(f'{k}={v["balanced"]:.3f}' for k,v in out[g].items() if api or k=='majority' or k.startswith('combined') and k.endswith('seed71')),flush=True);save(path/'summary.json',out);save(path/'evaluation.json',records)
 print('COMPLETE',path,flush=True)
if __name__=='__main__':main()
