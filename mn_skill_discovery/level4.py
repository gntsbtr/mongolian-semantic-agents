"""MonTree feasibility: frozen reusable POS -> phrase type -> grammatical role skills."""
import argparse, collections as C, hashlib, json, random, time, re
from pathlib import Path
import numpy as np
import sklearn, scipy, sys
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score
from tree_parser_original import parse_ptb, norm, tagparts, GENRES

ROLES=('SBJ','OBJ','CMP','PRD','ADV','ADJ')
POS=set('NN NG JJ VS NC VDET3 RB CONJ CD PT NL POS VDET1 MD VF RN VT VDET2 NM PN2 VI PN3 NI RNN NCS ABR PO NB NPN PN4 PUN'.split())
PHRASE=set('NP VP ADVP ADJP SBAR S PP CP CONJP'.split())
BUDGETS=(24,96,384)
ARMS=('raw','pos','phrase','composed','shuffled','pos_phrase_independent')
H=FeatureHasher(n_features=2**15,input_type='string',alternate_sign=True)
def load(data):
    roots=[];seen=set();manifest=[]
    for g in GENRES:
        files=[f for f in sorted(data.rglob('*.tbf')) if g in f.name.lower()]
        if len(files)!=1:raise ValueError(f'Expected one {g} .tbf, found {len(files)}')
        f=files[0];b=f.read_bytes();trees=parse_ptb(b.decode('utf-8-sig')); n=0
        for i,t in enumerate(trees):
            w=[]; pos={}; spans=C.defaultdict(set); roles=C.defaultdict(set)
            def visit(node):
                if isinstance(node,str):w.append(node);return
                tag,ch=node;a=len(w)
                for c in ch:visit(c)
                z=len(w)
                if z<=a:return
                if z-a==1 and tag in POS and all(isinstance(c,str) for c in ch):pos[a]=tag
                typ=tag.split('-')[0]
                if typ in PHRASE:spans[a,z].add(typ)
                labs=tagparts(tag)&set(ROLES)
                if len(labs)==1:roles[a,z].update(labs)
            visit(t)
            key=norm(' '.join(w))
            if not key or key in seen:continue
            seen.add(key);n+=1
            def eligible(a,z):return 0<z-a<=24 and bool(re.search('[А-Яа-яЁёӨөҮү]',' '.join(w[a:z])))
            roots.append(dict(id=f'{g}:{i}',genre=g,w=w,pos=[(a,a+1,l) for a,l in sorted(pos.items())],phrase=[(a,z,next(iter(l))) for (a,z),l in sorted(spans.items()) if len(l)==1 and eligible(a,z)],role=[(a,z,next(iter(l))) for (a,z),l in sorted(roles.items()) if len(l)==1 and eligible(a,z)]))
        manifest.append(dict(genre=g,sha256=hashlib.sha256(b).hexdigest(),trees=len(trees),unique=n))
    return roots,manifest
def raw(w,a,b):
    x=[f'len={min(8,b-a)}',f'start={min(4,5*a//len(w))}',f'end={min(4,5*(b-1)//len(w))}',f'last={b==len(w)}']
    for name,i in [('first',a),('last',b-1),('prev',a-1),('next',b)]:
        s=w[i].casefold() if 0<=i<len(w) else '<BOUNDARY>'
        x.append(name+'='+s)
        for k in (1,2,3,4):x.extend([f'{name}:suffix{k}={s[-k:]}',f'{name}:prefix{k}={s[:k]}'])
        for k in (2,3):x.extend(f'{name}:ng{k}={s[j:j+k]}' for j in range(len(s)-k+1))
    return x
def examples(roots,task):
    return [(r['id'],r['w'],a,b,y) for r in roots for a,b,y in r[task]]
def matrix(rows):return H.transform(raw(w,a,b) for _,w,a,b,_ in rows)
def train(x,y,seed):
    return SGDClassifier(loss='log_loss',alpha=.001,max_iter=60,tol=1e-3,average=True,random_state=seed).fit(x,y)
def probs(m,x):return m.predict_proba(x).astype('float32')
def pos_predictions(m,roots):
    rows=[(r['id'],r['w'],i,i+1,'') for r in roots for i in range(len(r['w']))]
    pp=probs(m,matrix(rows));out={};j=0
    for r in roots:
        n=len(r['w']);out[r['id']]=pp[j:j+n];j+=n
    return out
def pooled(rows,cache):
    z=[]
    for rid,w,a,b,_ in rows:
        p=cache[rid];zero=np.zeros(p.shape[1],dtype='float32')
        z.append(np.concatenate([p[a],p[b-1],p[a:b].mean(0),p[a-1] if a else zero,p[b] if b<len(w) else zero]))
    return csr_matrix(np.asarray(z))
def add(*x):return hstack(x,format='csr')
def labels(rows):return [r[4] for r in rows]
def pseudo(y,seed):
    y=list(y);random.Random(seed).shuffle(y);return y
def score(y,p):
    return dict(n=len(y),accuracy=float(accuracy_score(y,p)),balanced=float(balanced_accuracy_score(y,p)),macro_f1=float(f1_score(y,p,average='macro',zero_division=0)))
def balanced(rows,n,seed):
    rng=random.Random(seed);out=[]
    for l in ROLES:
        q=[r for r in rows if r[4]==l];rng.shuffle(q)
        assert len(q)>=n,(l,len(q),n)
        out+=q[:n]
    return out
def ids(rows):return [f'{r[0]}:{r[2]}:{r[3]}' for r in rows]
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--profile',choices=['pilot','full'],default='pilot');p.add_argument('--out',type=Path,default=Path('runs/level4'));a=p.parse_args()
    roots,manifest=load(a.data);a.out.mkdir(parents=True,exist_ok=True)
    assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096, 'Unexpected corpus extraction; use original four MonTree v3 files'
    seeds=(71,) if a.profile=='pilot' else (71,72,73)
    source_n=256;test_n=80
    print('CORPUS',len(roots),'unique roots',sum(len(r['role']) for r in roots),'role spans',flush=True)
    print('COUNTS',{g:{t:sum(len(r[t]) for r in roots if r['genre']==g) for t in ('pos','phrase','role')} for g in GENRES},flush=True)
    output={'profile':a.profile,'versions':{'python':sys.version,'sklearn':sklearn.__version__,'numpy':np.__version__,'scipy':scipy.__version__},'files':manifest,'config':{'source_roots_per_skill':source_n,'budgets':BUDGETS,'test_per_class':test_n,'seeds':seeds},'folds':[]}
    def save(): (a.out/'summary.json').write_text(json.dumps(output,indent=2,ensure_ascii=False))
    for g in GENRES:
      held=[r for r in roots if r['genre']==g];test=balanced(examples(held,'role'),test_n,91)
      held_pos=examples(held,'pos');held_ph=examples(held,'phrase')
      for seed in seeds:
        start=time.monotonic();pool=[r for r in roots if r['genre']!=g];random.Random(seed).shuffle(pool)
        posroots=pool[:source_n];phroots=pool[source_n:2*source_n];targetroots=pool[2*source_n:]
        groups=[{r['id'] for r in q} for q in (posroots,phroots,targetroots,held)]
        assert all(not groups[i]&groups[j] for i in range(4) for j in range(i))
        posrows=examples(posroots,'pos');phrows=examples(phroots,'phrase');target=balanced(examples(targetroots,'role'),max(BUDGETS)//6,seed)
        assert set(labels(target))==set(ROLES);assert len(set(ids(target)))==len(target)
        xp=matrix(posrows);mp=train(xp,labels(posrows),seed);mp0=train(xp,pseudo(labels(posrows),seed+11),seed)
        targets=target+test;target_root_ids={q[0] for q in target};other=phroots+held+[r for r in targetroots if r['id'] in target_root_ids]
        pc=pos_predictions(mp,other);pc0=pos_predictions(mp0,other)
        xph=matrix(phrows);pph=pooled(phrows,pc);pph0=pooled(phrows,pc0)
        mf=train(xph,labels(phrows),seed);mc=train(add(xph,pph),labels(phrows),seed);mc0=train(add(xph,pph0),pseudo(labels(phrows),seed+19),seed)
        x=matrix(targets);z=pooled(targets,pc);z0=pooled(targets,pc0)
        f=csr_matrix(probs(mf,x));c=csr_matrix(probs(mc,add(x,z)));c0=csr_matrix(probs(mc0,add(x,z0)))
        inputs={'raw':x,'pos':add(x,z),'phrase':add(x,f),'composed':add(x,z,c),'shuffled':add(x,z0,c0),'pos_phrase_independent':add(x,z,f)}
        hp=matrix(held_pos);hf=matrix(held_ph);hpz=pooled(held_ph,pc)
        diag={'pos':score(labels(held_pos),mp.predict(hp)),'phrase_raw':score(labels(held_ph),mf.predict(hf)),'phrase_composed':score(labels(held_ph),mc.predict(add(hf,hpz)))}
        row={'genre':g,'seed':seed,'source_labels':{'pos':len(posrows),'phrase':len(phrows)},'source_ids':{'pos':sorted(groups[0]),'phrase':sorted(groups[1])},'target_ids':{},'test_ids':ids(test),'source_diagnostics':diag,'results':{}}
        y=labels(targets);n=len(target)
        for b in BUDGETS:
          # balanced() returns class-major rows so take nested prefixes for each class
          idx=[i for i,r in enumerate(target) if i%(max(BUDGETS)//6)<b//6]
          assert len(idx)==b and C.Counter(y[i] for i in idx)=={l:b//6 for l in ROLES}
          row['target_ids'][str(b)]=[ids(target)[i] for i in idx]
          row['results'][str(b)]={}
          for arm,xx in inputs.items():
            model=train(xx[idx],[y[i] for i in idx],seed)
            pred=model.predict(xx[n:]);row['results'][str(b)][arm]=dict(score(y[n:],pred),predictions=pred.tolist())
          print(g,seed,b,' '.join(f'{arm}={v["balanced"]*100:.1f}' for arm,v in row['results'][str(b)].items()),flush=True)
        row['test_gold']=labels(test);row['seconds']=time.monotonic()-start;output['folds'].append(row);save()
    summary={}
    for b in BUDGETS:
        summary[str(b)]={arm:float(np.mean([f['results'][str(b)][arm]['balanced'] for f in output['folds']])) for arm in ARMS}
    contrasts={}
    for b in BUDGETS:
        contrasts[str(b)]={base:[float(f['results'][str(b)]['composed']['balanced']-f['results'][str(b)][base]['balanced']) for f in output['folds']] for base in ('raw','shuffled','pos_phrase_independent','pos','phrase')}
    output['mean_balanced']=summary;output['composed_deltas']=contrasts;save()
    print('FINAL',json.dumps(summary),flush=True);print('COMPLETE',a.out/'summary.json',flush=True)
if __name__=='__main__':main()
