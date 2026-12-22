"""Chronological skill reuse and dependency revision with matched label budgets."""
import argparse, itertools, json, random, statistics as S, collections as C, sys
from pathlib import Path
import numpy as np
import sklearn
from scipy.sparse import csr_matrix
from level4 import load, examples, matrix, train, probs, pos_predictions, pooled, add, labels, ids, score, pseudo, GENRES, ROLES
TASKS={'pos':('NN','NG','VS','JJ','NC','VDET3'),'phrase':('NP','VP','S','SBAR'),'role':ROLES}
def draw(rows,cls,n,seed):
    rng=random.Random(seed);out=[]
    for k in cls:
        q=[r for r in rows if r[4]==k];rng.shuffle(q)
        assert len(q)>=n,(k,len(q),n)
        out+=q[:n]
    return out
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--profile',choices=['pilot','full'],default='pilot');p.add_argument('--out',type=Path,default=Path('runs/continual'));a=p.parse_args()
    roots,files=load(a.data);assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096
    prev=set(json.loads((Path(__file__).parent/'previous_role_test_ids.json').read_text()))
    a.out.mkdir(parents=True,exist_ok=True);out={'profile':a.profile,'files':files,'versions':{'python':sys.version,'sklearn':sklearn.__version__},'folds':[]}
    def save(): (a.out/'summary.json').write_text(json.dumps(out,indent=2))
    tasks=list(TASKS);orders=list(itertools.permutations(tasks)) if a.profile=='full' else [tuple(tasks[i:]+tasks[:i]) for i in range(3)]
    for g in GENRES:
      held=[r for r in roots if r['genre']==g];test={}
      for t,cls in TASKS.items():
        q=examples(held,t)
        if t=='role':q=[r for r,i in zip(q,ids(q)) if i not in prev]
        test[t]=draw(q,cls,30,941)
      for seed in ((101,) if a.profile=='pilot' else (101,102,103)):
        pool=[r for r in roots if r['genre']!=g];random.Random(seed).shuffle(pool)
        pools={t:pool[i::3] for i,t in enumerate(tasks)}
        tr={};rev={}
        for t,cls in TASKS.items():
          q=pools[t];n=int(.75*len(q));tr[t]=draw(examples(q[:n],t),cls,64,seed);rev[t]=draw(examples(q[n:],t),cls,16,seed+300)
        # All train and revision roots exclusive by task and phase, plus unseen test genre.
        groups=[{r[0] for r in rows} for rows in (*tr.values(),*rev.values())]+[{r['id'] for r in held}]
        assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
        for b in ((16,) if a.profile=='pilot' else (4,16,64)):
          trainrows={t:[r for i,r in enumerate(tr[t]) if i%64<b] for t in tasks}
          core={};shuf={};updated={}
          for t in tasks:
            rr=trainrows[t];x=matrix(rr);y=labels(rr)
            core[t]=train(x,y,seed);shuf[t]=train(x,pseudo(y,seed+19),seed)
            q=rr+rev[t];updated[t]=train(matrix(q),labels(q),seed)
          # Cache source predictions on every other task's train/test inputs.
          combined={t:trainrows[t]+test[t] for t in tasks}
          X={t:matrix(rr) for t,rr in combined.items()};blocks={}
          for kind,bank in [('real',core),('shuffled',shuf),('updated',updated)]:
            for k,model in bank.items():
              for t,rr in combined.items():
                if k==t:continue
                if k=='pos':
                  used={r[0] for r in rr}
                  pp=pos_predictions(model,[r for r in roots if r['id'] in used])
                  z=pooled(rr,pp)
                else:z=csr_matrix(probs(model,X[t]))
                blocks[kind,k,t]=z
          def feat(t,parents,kind='real',changed=None):
            if not parents:return X[t]
            return add(X[t],*[blocks['updated' if k==changed else kind,k,t] for k in parents])
          def fit(t,z):
            n=len(trainrows[t]);return train(z[:n],labels(trainrows[t]),seed)
          def evaluate(t,model,z):
            n=len(trainrows[t]);p=model.predict(z[n:]);return dict(score(labels(test[t]),p),predictions=p.tolist())
          for order in orders:
            row={'genre':g,'seed':seed,'labels_per_class':b,'order':order,'labels_total':sum(len(q) for q in trainrows.values()),'revision_labels':len(rev[order[0]]),'train_ids':{t:ids(q) for t,q in trainrows.items()},'rev_ids':{t:ids(q) for t,q in rev.items()},'test_ids':{t:ids(q) for t,q in test.items()},'gold':{t:labels(q) for t,q in test.items()},'stages':[],'revision':{}}
            library=[];heads={}
            for t in order:
              # These are the acquired raw skill cores; check the schedule, not future task labels.
              parents=list(library);zr=feat(t,parents);zs=feat(t,parents,'shuffled')
              mr=fit(t,zr);ms=fit(t,zs)
              row['stages'].append({'task':t,'parents':parents,'independent':evaluate(t,core[t],X[t]),'reused':evaluate(t,mr,zr),'shuffled':evaluate(t,ms,zs)})
              heads[t]=mr;library.append(t)
            # All arms pay exactly the same new labels for the first task.
            first=order[0]
            row['revision'][first]={'before':row['stages'][0]['reused'],'after':evaluate(first,updated[first],X[first])}
            for i,t in enumerate(order[1:],1):
              parents=list(order[:i]);z=feat(t,parents,changed=first)
              row['revision'][t]={'pinned':row['stages'][i]['reused'],'live':evaluate(t,heads[t],z),'replay':evaluate(t,fit(t,z),z)}
            out['folds'].append(row)
          print(g,seed,b,'orders',len(orders),'complete',flush=True);save()
    avg={}
    for b in sorted({r['labels_per_class'] for r in out['folds']}):
      rows=[r for r in out['folds'] if r['labels_per_class']==b];rec={}
      for i in range(3):
        rec[str(i+1)]={k:S.mean(r['stages'][i][k]['balanced'] for r in rows) for k in ('independent','reused','shuffled')}
      changes=[r['revision'][t] for r in rows for t in r['order'][1:]]
      rec['revision']={'first_before':S.mean(r['revision'][r['order'][0]]['before']['balanced'] for r in rows),'first_after':S.mean(r['revision'][r['order'][0]]['after']['balanced'] for r in rows),**{k:S.mean(c[k]['balanced'] for c in changes) for k in ('pinned','live','replay')}}
      avg[str(b)]=rec
    out['aggregates']=avg;save();print('FINAL',json.dumps(avg),flush=True)
if __name__=='__main__':main()
