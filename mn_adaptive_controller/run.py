"""Adaptive allocation from prior supervised learning episodes on MonTree v3."""
import argparse, collections as C, json, random, statistics as S, sys, warnings
from pathlib import Path
import numpy as np
import sklearn, scipy
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from scipy.sparse import csr_matrix
from budget import (TASKS,NAMES,BATCH,ROUNDS,DEV,TEST_PER_CLASS,GENRES,draw,interleave,
                    roots_of,avg,entropy,policy_choice,write)
from level4 import load,examples,matrix,train,probs,pooled,labels,ids,score,add
POLICIES=('uniform','random','weakest','uncertainty','ucb','historical_mean',
          'frozen_context','shuffled_context','adaptive_context')
META_EPISODES=4
META_ROLLOUTS=4
EVAL_SEEDS=(201,202,203)

def divide(roots,genre):
    # Split within each non-target genre, permanently, before any reward is observed.
    meta=[];adapt=[];held=[]
    for g in GENRES:
        rr=[r for r in roots if r['genre']==g]
        if g==genre:held+=rr;continue
        random.Random(1241+GENRES.index(g)).shuffle(rr)
        n=len(rr)//2;meta+=rr[:n];adapt+=rr[n:]
    return meta,adapt,held

def partition(pool,held,seed):
    pool=list(pool);random.Random(seed).shuffle(pool);d={}
    for i,(t,cls) in enumerate(TASKS.items()):
        q=pool[i::3];n=int(len(q)*.75)
        queue=interleave(draw(examples(q[:n],t),cls,(ROUNDS+1)*BATCH//len(cls),seed),BATCH)
        dev=[r for group in draw(examples(q[n:],t),cls,DEV//len(cls),seed+1) for r in group]
        test=[] if held is None else [r for group in draw(examples(held,t),cls,TEST_PER_CLASS,943) for r in group]
        d[t]=dict(queue=queue,dev=dev,test=test)
    gg=[roots_of(d[t][k]) for t in NAMES for k in ('queue','dev')]
    assert all(not gg[i]&gg[j] for i in range(len(gg)) for j in range(i))
    assert not set.union(*gg)&set.union(*(roots_of(d[t]['test']) for t in NAMES))
    return d

class Env:
    def __init__(self,roots,d,seed):
        self.d=d;self.seed=seed;self.qlen=(ROUNDS+1)*BATCH
        self.rows={t:d[t]['queue']+d[t]['dev']+d[t]['test'] for t in NAMES}
        self.x={t:matrix(r) for t,r in self.rows.items()}
        self.token={}
        for t in NAMES:
            rr=[r for r in roots if r['id'] in roots_of(self.rows[t])]
            tok=[(r['id'],r['w'],i,i+1,'') for r in rr for i in range(len(r['w']))]
            self.token[t]=(rr,matrix(tok))
        self.core={};self.blocks={};self.cache={}
    def core_model(self,t,b):
        key=t,b
        if key not in self.core:
            n=b*BATCH;self.core[key]=train(self.x[t][:n],labels(self.d[t]['queue'][:n]),self.seed)
        return self.core[key]
    def block(self,k,b,t):
        key=k,b,t
        if key not in self.blocks:
            m=self.core_model(k,b)
            if k=='pos':
                rr,x=self.token[t];p=probs(m,x);offset=0;pc={}
                for r in rr:
                    n=len(r['w']);pc[r['id']]=p[offset:offset+n];offset+=n
                self.blocks[key]=pooled(self.rows[t],pc)
            else:self.blocks[key]=csr_matrix(probs(m,self.x[t]))
        return self.blocks[key]
    def evaluate(self,counts):
        key=tuple(counts[t] for t in NAMES)
        if key not in self.cache:
            result=dict(counts=dict(counts),dev={},test={},uncertainty={},predictions={})
            for t in NAMES:
                n=counts[t]*BATCH;z=add(self.x[t],*[self.block(k,counts[k],t) for k in NAMES if k!=t])
                m=train(z[:n],labels(self.d[t]['queue'][:n]),self.seed)
                y=m.predict(z[self.qlen:self.qlen+DEV]).tolist()
                result['dev'][t]=score(labels(self.d[t]['dev']),y)
                result['predictions'][t]={'dev':y}
                if self.d[t]['test']:
                    y=m.predict(z[self.qlen+DEV:]).tolist()
                    result['test'][t]=score(labels(self.d[t]['test']),y)
                    result['predictions'][t]['test']=y
                result['uncertainty'][t]=entropy(probs(m,z[n:n+BATCH])) if n<self.qlen else None
            self.cache[key]=result
        return self.cache[key]

def view(state,history,i):
    return dict(counts=state['counts'].copy(),dev=state['dev'],uncertainty=state['uncertainty'],
                history=history.copy(),allowed=[t for t in NAMES if state['counts'][t]<ROUNDS+1],
                remaining_batches=ROUNDS-i)

def features(v,t):
    # Action identity and action-relative state (no genre, test metrics or gold).
    hist=[r['dev_gain'] for r in v['history'] if r['action']==t]
    u=v['uncertainty'][t];acc=v['dev'][t]['balanced']
    return [float(t==k) for k in NAMES]+[v['counts'][t]/7,acc,u,
            avg(v['dev']),v['remaining_batches']/ROUNDS,len(hist)/ROUNDS,
            5*S.mean(hist) if hist else 0.0]+[v['counts'][k]/7 for k in NAMES]+[v['dev'][k]['balanced'] for k in NAMES]

def choose(pol,v,rng,archive,online):
    if pol in POLICIES[:5]:return policy_choice(pol,v,rng)
    if pol=='historical_mean':
        return max(v['allowed'],key=lambda t:S.mean([r['reward'] for r in archive if r['action']==t] or [0]))
    rows=archive+online if pol=='adaptive_context' else archive
    x=np.array([r['features'] for r in rows]);y=np.array([r['reward'] for r in rows])*100
    if pol=='shuffled_context':y=np.random.default_rng(291).permutation(y)
    weight=np.ones(len(rows))
    if pol=='adaptive_context':weight[len(archive):]=4
    model=Ridge(alpha=1.0).fit(x,y,sample_weight=weight)
    return v['allowed'][int(np.argmax(model.predict([features(v,t) for t in v['allowed']])))]

def rollout(env,pol,seed,archive=None):
    counts=dict.fromkeys(NAMES,1);steps=[env.evaluate(counts)];history=[];online=[]
    rng=random.Random(seed)
    for i in range(ROUNDS):
        v=view(steps[-1],history,i);t=choose(pol,v,rng,archive or [],online)
        counts[t]+=1;s=env.evaluate(counts);gain=avg(s['dev'])-avg(steps[-1]['dev'])
        online.append(dict(action=t,features=features(v,t),reward=gain))
        history.append(dict(action=t,dev_gain=gain));steps.append(s)
    return dict(policy=pol,seed=seed,actions=[r['action'] for r in history],history=history,transitions=online,steps=steps)

def data_record(d):
    return {t:{k:dict(ids=ids(rows),gold=labels(rows)) for k,rows in x.items()} for t,x in d.items()}

def costs(episodes):
    # Count unique actually consumed annotations, not entire unpurchased queues.
    seen=set()
    for e in episodes:
        for t in NAMES:
            n=max(r['steps'][-1]['counts'][t] for r in e['runs'])*BATCH
            for k,limit in [('queue',n),('dev',DEV)]:
                seen.update((t,x) for x in e['data'][t][k]['ids'][:limit])
    return len(seen)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise SystemExit('Use a new --out directory.')
    roots,manifest=load(a.data)
    assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096
    # Check every split before training; no model runs or tuning here.
    for g in GENRES:
        m,e,h=divide(roots,g)
        for j in range(META_EPISODES):partition(m,None,1001+j)
        for seed in EVAL_SEEDS:partition(e,h,seed)
    warnings.filterwarnings('once',category=ConvergenceWarning)
    a.out.mkdir(parents=True);out=dict(complete=False,files=manifest,versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),policies=POLICIES,meta_episodes=META_EPISODES,meta_rollouts=META_ROLLOUTS,eval_seeds=EVAL_SEEDS,batch=BATCH,rounds=ROUNDS,folds=[])
    print('PREFLIGHT PASS: four genres; disjoint historical/adaptation/test roots; 216 training + 288 validation labels per evaluation policy',flush=True)
    for g in GENRES:
        m,e,h=divide(roots,g);fold=dict(genre=g,meta=[],evaluation=[]);archive=[]
        for j in range(META_EPISODES):
            seed=1001+j;d=partition(m,None,seed);env=Env(m,d,seed);runs=[]
            for k in range(META_ROLLOUTS):
                r=rollout(env,'random',10000+100*j+k);runs.append(r);archive+=r['transitions']
            fold['meta'].append(dict(seed=seed,data=data_record(d),runs=runs))
            print(g,'historical episode',j+1,'/',META_EPISODES,'transitions',len(archive),flush=True)
        fold['historical_unique_labels']=costs(fold['meta'])
        for seed in EVAL_SEEDS:
            d=partition(e,h,seed);env=Env(e+h,d,seed);runs=[]
            for pol in POLICIES:
                r=rollout(env,pol,seed+700,archive);runs.append(r)
                print(g,seed,pol,'/'.join(r['actions']),'test',round(100*avg(r['steps'][-1]['test']),2),flush=True)
            fold['evaluation'].append(dict(seed=seed,data=data_record(d),runs=runs))
        out['folds'].append(fold);write(a.out/'summary.json',out)
    out['aggregate']={}
    for pol in POLICIES:
        rr=[r for f in out['folds'] for e in f['evaluation'] for r in e['runs'] if r['policy']==pol]
        out['aggregate'][pol]=dict(test_curve=[S.mean(avg(r['steps'][i]['test']) for r in rr) for i in range(ROUNDS+1)],dev_curve=[S.mean(avg(r['steps'][i]['dev']) for r in rr) for i in range(ROUNDS+1)],actions=dict(C.Counter(x for r in rr for x in r['actions'])))
    out['complete']=True;write(a.out/'summary.json',out)
    for pol,v in out['aggregate'].items():print(f'{pol:20} final={100*v["test_curve"][-1]:.2f}% | curve mean={100*S.mean(v["test_curve"]):.2f}%')
    print('COMPLETE:',a.out/'summary.json')
if __name__=='__main__':main()
