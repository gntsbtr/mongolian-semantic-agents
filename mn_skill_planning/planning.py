"""Budgeted acquisition planning using a learned response surface."""
import argparse, collections as C, hashlib, itertools, json, random, statistics as S, sys, warnings
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.exceptions import ConvergenceWarning
from run import (NAMES,GENRES,BATCH,ROUNDS,DEV,META_EPISODES,EVAL_SEEDS,Env,divide,partition,
                 data_record,load,avg,view,choose,write,sklearn,scipy)
INITIAL=(1,)*len(NAMES)
ARMS=('uniform','random','ucb','adaptive_context','greedy_surface','plan_additive',
      'plan_frozen','plan_shuffled','plan_adaptive','plan_supported')
OLD=('uniform','random','ucb','adaptive_context')
def state(s):return tuple(s['counts'][t] for t in NAMES)
def ctx(s):return [s['dev'][t]['balanced'] for t in NAMES]
def moves(c,n):
    # All feasible allocations of exactly n remaining batches.
    return [tuple(x+y for x,y in zip(c,d)) for d in itertools.product(range(n+1),repeat=len(c)) if sum(d)==n]
def advance(c,t):
    return tuple(x+(i==t) for i,x in enumerate(c))
def design(c,initial,additive=False):
    x=(np.asarray(c,dtype=float)-1)/ROUNDS
    z=np.asarray(initial)-.5
    # zero at the initial allocation; regularized quadratic response surface.
    f=list(x)+list(x*x)+list((x[:,None]*z[None,:]).ravel())
    if not additive:f += [x[i]*x[j] for i in range(len(x)) for j in range(i+1,len(x))]
    return f
def sample(s,initial):return dict(counts=list(state(s)),context=ctx(initial),gain=avg(s['dev'])-avg(initial['dev']))
def historical(f):
    observations=[];transitions=[]
    for e in f['meta']:
        seen={}
        for r in e['runs']:
            transitions+=r['transitions']
            for s in r['steps']:
                q=sample(s,r['steps'][0]);c=tuple(q['counts'])
                if c in seen:assert q==seen[c]
                seen[c]=q
        observations+=list(seen.values())
    return observations,transitions
def surface(arch,observed,additive=False,shuffle=False,frozen=False):
    rows=arch if frozen else arch+observed
    y=np.array([r['gain'] for r in rows])*100
    if shuffle:y[:len(arch)]=np.random.default_rng(942).permutation(y[:len(arch)])
    w=np.ones(len(rows));w[len(arch):]=4.0
    return Ridge(alpha=.25,fit_intercept=False).fit(
        [design(r['counts'],r['context'],additive) for r in rows],y,sample_weight=w)
def planned_action(arm,steps,arch):
    c=state(steps[-1]);remaining=ROUNDS-sum(x-1 for x in c)
    initial=ctx(steps[0]);obs=[sample(s,steps[0]) for s in steps]
    add=arm=='plan_additive'
    model=surface(arch,obs,additive=add,shuffle=arm=='plan_shuffled',frozen=arm=='plan_frozen')
    def pred(cs):return model.predict([design(q,initial,add) for q in cs])
    horizon=1 if arm=='greedy_surface' else remaining
    targets=moves(c,horizon)
    if arm=="plan_supported":
        support={tuple(r["counts"]) for r in arch if sum(r["counts"])==len(NAMES)+ROUNDS}
        targets=[q for q in targets if q in support]
        assert targets,"No feasible historically observed terminal allocation"
    values=pred(targets)
    # Maximize predicted terminal gain; exact tie-break independent of data.
    k=int(np.argmax(values));target=targets[k]
    allowed=[i for i in range(len(c)) if target[i]>c[i]]
    marginal=pred([advance(c,i) for i in allowed])
    i=allowed[int(np.argmax(marginal))]
    return NAMES[i],dict(target=list(target),horizon=horizon,predicted_gain_pp=float(values[k]))
def rollout(env,arm,seed,arch,transitions):
    c=dict.fromkeys(NAMES,1);steps=[env.evaluate(c)];hist=[];online=[];plans=[]
    rng=random.Random(seed)
    from run import features
    for i in range(ROUNDS):
        v=view(steps[-1],hist,i)
        if arm in OLD:
            t=choose(arm,v,rng,transitions,online);plan=None
        else:t,plan=planned_action(arm,steps,arch)
        c[t]+=1;s=env.evaluate(c);reward=avg(s['dev'])-avg(steps[-1]['dev'])
        hist.append(dict(action=t,dev_gain=reward));online.append(dict(action=t,features=features(v,t),reward=reward))
        steps.append(s);plans.append(plan)
    return dict(policy=arm,seed=seed,steps=steps,history=hist,plans=plans,actions=[r['action'] for r in hist])
def verify_history(old,manifest,roots):
    assert old['complete'] and old['files']==manifest
    assert old['batch']==BATCH and old['rounds']==ROUNDS
    assert old['meta_episodes']==META_EPISODES
    assert [f['genre'] for f in old['folds']]==list(GENRES)
    for f in old['folds']:
        m,e,h=divide(roots,f['genre'])
        assert len(f['meta'])==META_EPISODES
        for j,ep in enumerate(f['meta']):
            assert ep['seed']==1001+j
            assert ep['data']==data_record(partition(m,None,ep['seed']))
        for seed,ep in zip(EVAL_SEEDS,f['evaluation']):
            assert ep['seed']==seed
            assert ep['data']==data_record(partition(e,h,seed))
def report(out):
    out['aggregate']={}
    for arm in ARMS:
        runs=[r for f in out['folds'] for e in f['episodes'] for r in e['runs'] if r['policy']==arm]
        curve=[S.mean(avg(r['steps'][i]['test']) for r in runs) for i in range(ROUNDS+1)]
        out['aggregate'][arm]=dict(test_curve=curve,final=curve[-1],curve_mean=S.mean(curve),
          final_counts=dict.fromkeys(NAMES,0))
        for r in runs:
            for t in NAMES:out['aggregate'][arm]['final_counts'][t]+=r['steps'][-1]['counts'][t]-1
    for k in ('oracle_dev','oracle_test'):
        out['aggregate'][k]={'final':S.mean(avg(e['terminal'][e[k]]['test']) for f in out['folds'] for e in f['episodes'])}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise SystemExit('Use a new --out directory.')
    b=a.history.read_bytes();old=json.loads(b);roots,manifest=load(a.data)
    verify_history(old,manifest,roots)
    warnings.filterwarnings('once',category=ConvergenceWarning)
    a.out.mkdir(parents=True);out=dict(complete=False,history_sha256=hashlib.sha256(b).hexdigest(),files=manifest,
      versions=dict(python=sys.version,sklearn=sklearn.__version__,numpy=np.__version__,scipy=scipy.__version__),
      arms=list(ARMS),batch=BATCH,rounds=ROUNDS,folds=[])
    print('PREFLIGHT PASS: prior archive and all corpus splits match.',flush=True)
    for f in old['folds']:
        g=f['genre'];m,e,h=divide(roots,g);arch,tr=historical(f)
        fold=dict(genre=g,historical=arch,transitions=tr,historical_unique_labels=f['historical_unique_labels'],episodes=[])
        for seed in EVAL_SEEDS:
            d=partition(e,h,seed);env=Env(e+h,d,seed)
            ep=dict(seed=seed,data=data_record(d),runs=[])
            for arm in ARMS:
                r=rollout(env,arm,seed+700,arch,tr);ep['runs'].append(r)
                print(g,seed,arm,round(100*avg(r['steps'][-1]['test']),2),state(r['steps'][-1]),flush=True)
            # Offline diagnostic AFTER all feasible policies finish. No oracle outcomes reach any controller.
            terminal=[env.evaluate(dict(zip(NAMES,q))) for q in moves(INITIAL,ROUNDS)]
            ep['terminal']=terminal
            ep['oracle_dev']=max(range(len(terminal)),key=lambda i:avg(terminal[i]['dev']))
            ep['oracle_test']=max(range(len(terminal)),key=lambda i:avg(terminal[i]['test']))
            print(g,seed,'oracle dev/test',*[round(100*avg(terminal[ep[k]]['test']),2) for k in ('oracle_dev','oracle_test')],flush=True)
            fold['episodes'].append(ep)
        out['folds'].append(fold);write(a.out/'summary.json',out)
    report(out);out['complete']=True;write(a.out/'summary.json',out)
    for k,v in out['aggregate'].items():print(f'{k:20} {100*v["final"]:.2f}%')
    print('COMPLETE',a.out/'summary.json')
if __name__=='__main__':main()
