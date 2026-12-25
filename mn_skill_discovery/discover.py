"""Error-conditioned discovery of reusable POS abstractions from real MonTree labels."""
import argparse,collections as C,itertools,json,random,statistics as S,sys,warnings
from pathlib import Path
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from level4 import (load,examples,ids,labels,matrix,train,probs,pooled,add,score,GENRES,ROLES,sklearn,scipy)
POS_CLASSES=tuple(sorted(('NN','NG','VS','JJ','NC','VDET3')))
PHRASE_CLASSES=('NP','VP','S','SBAR')
GROUPS=tuple(itertools.combinations(POS_CLASSES,2))
CANDIDATES=tuple('+'.join(g) for g in GROUPS)
SEEDS=(301,302,303)
ARMS=('raw','pos','error_guided','random_guided','shuffled_source')
ROUNDS=2;TOP=3;MARGIN=.01
POLS=ARMS[2:]

def draw(roots,task,classes,n,seed):
    rng=random.Random(seed);rr=examples(roots,task);out=[]
    for label in classes:
        q=[r for r in rr if r[4]==label];rng.shuffle(q)
        assert len(q)>=n,(task,label,len(q),n)
        out+=q[:n]
    assert len(ids(out))==len(set(ids(out)))
    return out

def split(roots,g,seed):
    held=[r for r in roots if r['genre']==g];pool=[r for r in roots if r['genre']!=g]
    random.Random(seed).shuffle(pool);n=int(.4*len(pool));src=pool[:n];p=pool[n:]
    d={'source':draw(src,'pos',POS_CLASSES,64,seed),
       'role_train':draw(p[0::4],'role',ROLES,16,seed+1),
       'proposal':draw(p[1::4],'role',ROLES,16,seed+2),
       'gate':draw(p[2::4],'role',ROLES,16,seed+3),
       'phrase_train':draw(p[3::4],'phrase',PHRASE_CLASSES,24,seed+4),
       'role_test':draw(held,'role',ROLES,30,943),
       'phrase_test':draw(held,'phrase',PHRASE_CLASSES,30,943)}
    rr=[{r[0] for r in d[k]} for k in ('source','role_train','proposal','gate','phrase_train')]
    rr.append({r[0] for k in ('role_test','phrase_test') for r in d[k]})
    assert all(not rr[i]&rr[j] for i in range(len(rr)) for j in range(i))
    return d

def record(d):return {k:dict(ids=ids(v),gold=labels(v)) for k,v in d.items()}
def save(path,s):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(s,ensure_ascii=False,indent=2));tmp.replace(path)

def ranking(gold,pred,posterior,available):
    """Mean within-role absolute gap between incorrect and correct span membership scores."""
    y=np.asarray(gold);p=np.asarray(pred);z=np.asarray(posterior,dtype=float)
    scores={}
    for name in available:
        idx=[POS_CLASSES.index(x) for x in name.split('+')];mass=z[:,idx].sum(axis=1)
        gaps=[]
        for role in ROLES:
            wrong=(y==role)&(p!=y);right=(y==role)&(p==y)
            if wrong.any() and right.any():gaps.append(abs(float(mass[wrong].mean()-mass[right].mean())))
        scores[name]=S.mean(gaps) if gaps else 0.
    return scores

def propose(pol,gold,pred,posterior,available,rng):
    if pol=='random_guided':return rng.sample(list(available),TOP),None
    scores=ranking(gold,pred,posterior,available)
    return sorted(available,key=lambda k:(-scores[k],k))[:TOP],scores

class Env:
    def __init__(self,roots,d,seed):
        self.d=d;self.seed=seed;self.x={k:matrix(v) for k,v in d.items()}
        self.keys=tuple(k for k in d if k!='source')
        rootset={r[0] for k in self.keys for r in d[k]}
        rr=[r for r in roots if r['id'] in rootset]
        self.token_roots=rr
        self.token_x=matrix([(r['id'],r['w'],i,i+1,'') for r in rr for i in range(len(r['w']))])
        self.source_y=labels(d['source']);self.blocks={}
        self.base=train(self.x['source'],self.source_y,seed)
        assert list(self.base.classes_)==list(POS_CLASSES)
        self.pc=self.predict_tokens(self.base)
        self.blocks['pos']={k:pooled(d[k],self.pc) for k in self.keys}
        self.posterior=np.array([self.pc[r[0]][r[2]:r[3]].mean(0) for r in d['proposal']])
        self.heads={}
    def predict_tokens(self,m):
        pp=probs(m,self.token_x);out={};i=0
        for r in self.token_roots:
            n=len(r['w']);out[r['id']]=pp[i:i+n];i+=n
        return out
    def block(self,name,shuffled):
        key=('shuffle:' if shuffled else '')+name
        if key not in self.blocks:
            members=set(name.split('+'));yy=[int(y in members) for y in self.source_y]
            if shuffled:random.Random(17001+self.seed+CANDIDATES.index(name)).shuffle(yy)
            m=train(self.x['source'],yy,self.seed);pc=self.predict_tokens(m)
            self.blocks[key]={k:pooled(self.d[k],pc) for k in self.keys}
        return key
    def predict(self,task,parts,selected,use_pos=True,shuffle=False):
        ks=(['pos'] if use_pos else [])+[self.block(g,shuffle) for g in selected]
        trainkey=task+'_train'
        def xx(k):return add(self.x[k],*[self.blocks[q][k] for q in ks]) if ks else self.x[k]
        key=(task,tuple(ks))
        if key not in self.heads:self.heads[key]=train(xx(trainkey),labels(self.d[trainkey]),self.seed)
        model=self.heads[key]
        return {k:model.predict(xx(k)).tolist() for k in parts}

def discover(env,pol):
    selected=[];attempted=set();events=[];rng=random.Random(env.seed+5000);shuffle=pol=='shuffled_source'
    for i in range(ROUNDS):
        prev=env.predict('role',('proposal','gate'),selected,shuffle=shuffle)
        available=[g for g in CANDIDATES if g not in attempted]
        choices,ranks=propose(pol,labels(env.d['proposal']),prev['proposal'],env.posterior,available,rng)
        gate_y=labels(env.d['gate']);base=score(gate_y,prev['gate'])['balanced']
        trials=[]
        for g in choices:
            pred=env.predict('role',('gate',),selected+[g],shuffle=shuffle)['gate']
            trials.append(dict(group=g,predictions=pred,balanced=score(gate_y,pred)['balanced']))
        best=max(trials,key=lambda r:r['balanced']);gain=best['balanced']-base
        accepted=best['group'] if gain+1e-12>=MARGIN else None
        events.append(dict(before=selected.copy(),proposal_predictions=prev['proposal'],
          gate_predictions=prev['gate'],candidate_scores=ranks,choices=choices,trials=trials,
          gate_before=base,gain=gain,accepted=accepted))
        attempted.update(choices)
        if accepted:selected.append(accepted)
    return selected,events

def final_eval(env,selected,use_pos,shuffle):
    # Held genre is used for ALL arms only after validation decisions have finished.
    roles=env.predict('role',('role_test',),selected,use_pos,shuffle)['role_test']
    phrases=env.predict('phrase',('phrase_test',),selected,use_pos,shuffle)['phrase_test']
    return {k:dict(predictions=p,**score(labels(env.d[k]),p)) for k,p in [('role_test',roles),('phrase_test',phrases)]}

def report(out):
    out['aggregate']={}
    for pol in ARMS:
        vv=[f['results'][pol] for f in out['folds']]
        out['aggregate'][pol]=dict(role=S.mean(v['final']['role_test']['balanced'] for v in vv),
          phrase=S.mean(v['final']['phrase_test']['balanced'] for v in vv),
          accepted=S.mean(len(v['selected']) for v in vv))

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise SystemExit('Use a fresh --out path.')
    roots,manifest=load(a.data);assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096
    for g in GENRES:
        for s in SEEDS:split(roots,g,s)
    warnings.filterwarnings('once',category=ConvergenceWarning)
    a.out.mkdir(parents=True)
    out=dict(complete=False,files=manifest,versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
      seeds=SEEDS,arms=ARMS,groups=CANDIDATES,rounds=ROUNDS,candidates_per_round=TOP,gate_margin=MARGIN,folds=[])
    print('PREFLIGHT PASS: 12 disjoint source/train/proposal/gate/transfer/test splits',flush=True)
    for g in GENRES:
        for seed in SEEDS:
            d=split(roots,g,seed);env=Env(roots,d,seed)
            result={k:dict(selected=[],events=[]) for k in ARMS}
            for pol in POLS:
                selected,events=discover(env,pol)
                result[pol]=dict(selected=selected,events=events)
            for pol,r in result.items():
                r['final']=final_eval(env,r['selected'],pol!='raw',pol=='shuffled_source')
                print(g,seed,pol,r['selected'],'role',round(100*r['final']['role_test']['balanced'],2),
                      'phrase',round(100*r['final']['phrase_test']['balanced'],2),flush=True)
            out['folds'].append(dict(genre=g,seed=seed,data=record(d),proposal_pos=env.posterior.tolist(),results=result))
            save(a.out/'summary.json',out)
    report(out);out['complete']=True;save(a.out/'summary.json',out)
    for pol,v in out['aggregate'].items():
        print(f"{pol:20} role={v['role']*100:.2f}% phrase={v['phrase']*100:.2f}% acquired={v['accepted']:.2f}")
    print('COMPLETE',a.out/'summary.json')
if __name__=='__main__':main()
