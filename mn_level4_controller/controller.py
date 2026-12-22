"""Validation-gated skill selection across three rotating new tasks. No model calls."""
import argparse, json, random, statistics as S, time, collections as C
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from level4 import (load, examples, matrix, train, probs, pos_predictions, pooled, add, labels, ids, score, GENRES, ROLES)
TASKS={'pos':('NN','NG','VS','JJ','NC','VDET3'),'phrase':('NP','VP','S','SBAR'),'role':ROLES}
BUDGETS=(4,16,64) # labels per class, identical within task
def draw(rows,classes,n,seed):
    rng=random.Random(seed);out=[]
    for k in classes:
        r=[x for x in rows if x[4]==k];rng.shuffle(r)
        assert len(r)>=n,(k,len(r),n)
        out+=r[:n]
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--profile',choices=['pilot','full'],default='pilot');p.add_argument('--out',type=Path,default=Path('runs/controller'));a=p.parse_args()
    roots,files=load(a.data);assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096
    prev=set(json.loads((Path(__file__).parent/'previous_role_test_ids.json').read_text()))
    a.out.mkdir(parents=True,exist_ok=True);output={'files':files,'profile':a.profile,'budget_per_class':BUDGETS,'dev_per_class':16,'test_per_class':30,'source_roots_per_task':192,'folds':[]}
    def save(): (a.out/'summary.json').write_text(json.dumps(output,indent=2))
    for g in GENRES:
        held=[r for r in roots if r['genre']==g];tests={}
        for t,cls in TASKS.items():
            q=examples(held,t)
            if t=='role':q=[r for r,i in zip(q,ids(q)) if i not in prev]
            tests[t]=draw(q,cls,30,941)
        for seed in ((81,) if a.profile=='pilot' else (81,82,83)):
            pool=[r for r in roots if r['genre']!=g];random.Random(seed).shuffle(pool)
            sr={t:pool[i*192:(i+1)*192] for i,t in enumerate(TASKS)}
            devroots=pool[576:832];trroots=pool[832:]
            groups=[{r['id'] for r in q} for q in (*sr.values(),devroots,trroots,held)]
            assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
            models={};cost={}
            for t in TASKS:
                rr=examples(sr[t],t);models[t]=train(matrix(rr),labels(rr),seed);cost[t]=len(rr)
            for t,cls in TASKS.items():
                start=time.monotonic();src=[k for k in TASKS if k!=t]
                tr=draw(examples(trroots,t),cls,64,seed);dev=draw(examples(devroots,t),cls,16,seed+300);test=tests[t]
                rr=tr+dev+test;x=matrix(rr);y=labels(rr);n=len(tr);m=len(dev)
                used={x[0] for x in rr};relevant=[r for r in roots if r['id'] in used]
                zs={}
                for k in src:
                    if k=='pos':zs[k]=pooled(rr,pos_predictions(models[k],relevant))
                    else:zs[k]=csr_matrix(probs(models[k],x))
                xx={'raw':x,src[0]:add(x,zs[src[0]]),src[1]:add(x,zs[src[1]]),'both':add(x,*[zs[k] for k in src])}
                row={'genre':g,'seed':seed,'target':t,'classes':cls,'source_cost':{k:cost[k] for k in src},'source_roots':{k:[r['id'] for r in sr[k]] for k in src},'train_ids':ids(tr),'dev_ids':ids(dev),'test_ids':ids(test),'test_gold':labels(test),'results':{}}
                for budget in BUDGETS:
                    idx=[i for i in range(n) if i%64<budget]
                    assert len(idx)==budget*len(cls)
                    results={}
                    for k,z in xx.items():
                        model=train(z[idx],[y[i] for i in idx],seed)
                        dp=model.predict(z[n:n+m]);tp=model.predict(z[n+m:])
                        results[k]={'dev':score(y[n:n+m],dp),'test':score(y[n+m:],tp),'predictions':tp.tolist()}
                    # predeclared: transfer only if dev improvement >= 2 percentage points; prefer fewer skills on ties
                    winner=max(xx,key=lambda k:(results[k]['dev']['balanced'],-(0 if k=='raw' else 2 if k=='both' else 1)))
                    chosen=winner if results[winner]['dev']['balanced']-results['raw']['dev']['balanced']>=.02 else 'raw'
                    row['results'][str(budget)]={'chosen':chosen,'arms':results,'oracle':max(results,key=lambda k:results[k]['test']['balanced'])}
                    print(g,seed,t,budget,'chosen',chosen,'raw',round(100*results['raw']['test']['balanced'],1),'both',round(100*results['both']['test']['balanced'],1),'selected',round(100*results[chosen]['test']['balanced'],1),flush=True)
                row['seconds']=time.monotonic()-start;output['folds'].append(row);save()
    output['aggregates']={}
    for b in BUDGETS:
        for t in TASKS:
            v=[r['results'][str(b)] for r in output['folds'] if r['target']==t]
            agg={k:S.mean(r['arms'][r[k] if k in ('chosen','oracle') else k]['test']['balanced'] for r in v) for k in ('raw','both','chosen','oracle')}
            agg['choices']=dict(C.Counter(r['chosen'] for r in v));output['aggregates'][f'{t}:{b}']=agg
    save();print('FINAL',json.dumps(output['aggregates']),flush=True)
if __name__=='__main__':main()
