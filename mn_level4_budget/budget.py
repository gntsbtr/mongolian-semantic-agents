"""Real MonTree budget allocation benchmark. Equal feedback and validation labels."""
import argparse, collections as C, hashlib, json, math, random, statistics as S, time, urllib.request
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from level4 import load,examples,matrix,train,probs,pos_predictions,pooled,labels,ids,score,add,GENRES,ROLES
TASKS={'pos':('NN','NG','VS','JJ','NC','VDET3'),'phrase':('NP','VP','S','SBAR'),'role':ROLES}
NAMES=list(TASKS)
BATCH=24;ROUNDS=6;DEV=96;TEST_PER_CLASS=30
POLICIES=('uniform','random','weakest','uncertainty','ucb')
def write(p,s):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(s,ensure_ascii=False,indent=2));tmp.replace(p)
def draw(rows,cls,n,seed):
    rng=random.Random(seed);out=[]
    for k in cls:
        q=[r for r in rows if r[4]==k];rng.shuffle(q)
        assert len(q)>=n,(k,len(q),n)
        out.append(q[:n])
    return out
def interleave(groups,b):
    # Each batch is class-balanced, each task costs exactly BATCH annotated spans.
    n=b//len(groups);return [r for j in range(0,len(groups[0]),n) for q in groups for r in q[j:j+n]]
def roots_of(rows):return {r[0] for r in rows}
def partitions(roots,genre,seed):
    held=[r for r in roots if r['genre']==genre];pool=[r for r in roots if r['genre']!=genre];random.Random(seed).shuffle(pool)
    d={}
    for i,(t,cls) in enumerate(TASKS.items()):
        q=pool[i::3];n=int(len(q)*.75)
        queue=interleave(draw(examples(q[:n],t),cls,(ROUNDS+1)*BATCH//len(cls),seed),BATCH)
        dev=[r for g in draw(examples(q[n:],t),cls,DEV//len(cls),seed+1) for r in g]
        test=[r for g in draw(examples(held,t),cls,TEST_PER_CLASS,943) for r in g]
        assert len(queue)==(ROUNDS+1)*BATCH and len(dev)==DEV
        d[t]={'queue':queue,'dev':dev,'test':test}
    groups=[roots_of(d[t][k]) for t in TASKS for k in ('queue','dev')]+[set.union(*(roots_of(d[t]['test']) for t in TASKS))]
    assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
    return d
def avg(metrics):return S.mean(v['balanced'] for v in metrics.values())
def entropy(p):
    p=np.maximum(p,1e-12);return float(np.mean(-np.sum(p*np.log(p),axis=1)/math.log(p.shape[1])))
class Environment:
    def __init__(self,roots,d,seed):
        self.d=d;self.seed=seed;self.roots=roots;self.core={};self.block={};self.cache={}
        # Read all *inputs* in fixed queues; labels are accessed only when a policy has purchased a prefix.
        self.rows={t:x['queue']+x['dev']+x['test'] for t,x in d.items()};self.x={t:matrix(r) for t,r in self.rows.items()}
        self.qlen=(ROUNDS+1)*BATCH
        self.relevant={t:[r for r in roots if r['id'] in roots_of(self.rows[t])] for t in TASKS}
    def get_core(self,t,n):
        key=t,n
        if key not in self.core:
            self.core[key]=train(self.x[t][:n],labels(self.d[t]['queue'][:n]),self.seed)
        return self.core[key]
    def feature(self,k,n,t):
        key=k,n,t
        if key not in self.block:
            m=self.get_core(k,n)
            self.block[key]=pooled(self.rows[t],pos_predictions(m,self.relevant[t])) if k=='pos' else csr_matrix(probs(m,self.x[t]))
        return self.block[key]
    def evaluate(self,counts):
        state=tuple(counts[t] for t in NAMES)
        if state in self.cache:return self.cache[state]
        dev={};test={};unc={};preds={}
        for t in NAMES:
            n=counts[t]*BATCH
            z=add(self.x[t],*[self.feature(k,counts[k]*BATCH,t) for k in NAMES if k!=t])
            head=train(z[:n],labels(self.d[t]['queue'][:n]),self.seed)
            dv=head.predict(z[self.qlen:self.qlen+DEV]);tp=head.predict(z[self.qlen+DEV:])
            dev[t]=score(labels(self.d[t]['dev']),dv);test[t]=score(labels(self.d[t]['test']),tp)
            preds[t]={'dev':dv.tolist(),'test':tp.tolist()}
            unc[t]=entropy(probs(head,z[n:n+BATCH])) if n<self.qlen else None
        result={'counts':dict(counts),'dev':dev,'test':test,'uncertainty':unc,'predictions':preds}
        self.cache[state]=result;return result

def policy_choice(policy,view,rng):
    # view intentionally excludes test metrics, gold, predictions, and unpurchased labels.
    counts=view['counts'];actions=view['allowed'];hist=view['history']
    if policy=='uniform':return min(actions,key=lambda t:(counts[t],NAMES.index(t)))
    if policy=='random':return rng.choice(actions)
    if policy=='weakest':return min(actions,key=lambda t:view['dev'][t]['balanced'])
    if policy=='uncertainty':return max(actions,key=lambda t:view['uncertainty'][t])
    if policy=='ucb':
        # One warm-up allocation per task, then empirical global dev gain + exploration bonus.
        observed={t:[r['dev_gain'] for r in hist if r['action']==t] for t in actions}
        return max(actions,key=lambda t:float('inf') if not observed[t] else S.mean(observed[t])+.025*math.sqrt(math.log(len(hist)+1)/len(observed[t])))
    raise ValueError(policy)
def live_choice(view,model,log):
    schema={'type':'object','properties':{'task':{'type':'string','enum':view['allowed']},'reason':{'type':'string'}},'required':['task','reason'],'additionalProperties':False}
    body={'model':model,'messages':[{'role':'system','content':'Allocate one batch of 24 annotated examples to one linguistic skill (pos: part of speech; phrase: phrase type; role: grammatical function). Each skill interacts with all others through learned predictions. Objective: maximize the unweighted mean balanced accuracy across all three tasks after the final batch. You have only the current dev scores, unlabeled predictive entropy, and past observed global dev gains. Future gains are unknown. Do not claim you know test results. Choose one allowed task in JSON. Keep the reason under 20 words.'},{'role':'user','content':json.dumps(view,ensure_ascii=False)}],'format':schema,'stream':False,'think':False,'options':{'temperature':0,'seed':31,'num_predict':512}}
    req=urllib.request.Request('http://127.0.0.1:11434/api/chat',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'});start=time.monotonic()
    with urllib.request.urlopen(req,timeout=180) as f:res=json.load(f)
    raw=res.get('message',{}).get('content','');entry={'request':body,'view':view,'raw':raw,'seconds':time.monotonic()-start}
    try:
        answer=json.loads(raw);assert answer['task'] in view['allowed'] and isinstance(answer['reason'],str);entry['selected']=answer['task']
    except (ValueError,TypeError,KeyError,AssertionError):
        entry['error']='invalid response';log.write(json.dumps(entry)+'\n');log.flush();raise RuntimeError('Invalid live allocation. No fallback executed.')
    log.write(json.dumps(entry)+'\n');log.flush();return entry['selected']
def run_policy(env,policy,seed,model,log,context):
    counts=dict.fromkeys(NAMES,1);history=[];steps=[env.evaluate(counts)];rng=random.Random(seed+700)
    for step in range(ROUNDS):
        previous=steps[-1]
        view={'context':context,'remaining_batches':ROUNDS-step,'batch_cost':BATCH,'counts':dict(counts),'dev':previous['dev'],'uncertainty':previous['uncertainty'],'history':history.copy(),'allowed':[t for t in NAMES if counts[t]<ROUNDS+1]}
        t=live_choice(view,model,log) if policy=='qwen' else policy_choice(policy,view,rng)
        counts[t]+=1;new=env.evaluate(counts);gain=avg(new['dev'])-avg(previous['dev'])
        history.append({'action':t,'dev_gain':gain});steps.append(new)
    return {'policy':policy,'actions':[h['action'] for h in history],'history':history,'steps':steps}
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--profile',choices=['pilot','full'],default='pilot');p.add_argument('--controller',choices=['offline','live'],default='offline');p.add_argument('--model',default='qwen3:4b');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():raise SystemExit('Use fresh output directory; previous results preserved.')
    roots,files=load(a.data);assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096
    model_digest=None
    if a.controller=='live':
        with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=10) as f:tags=json.load(f)['models']
        m=next((x for x in tags if a.model in (x.get('name'),x.get('model'))),None)
        if not m:raise SystemExit('Model not installed')
        model_digest=m.get('digest')
    a.out.mkdir(parents=True);out={'profile':a.profile,'controller':a.controller,'files':files,'batch':BATCH,'rounds':ROUNDS,'initial_labels':3*BATCH,'additional_labels':ROUNDS*BATCH,'validation_labels':3*DEV,'model':a.model,'model_digest':model_digest,'folds':[]}
    print('PREFLIGHT PASS: original MonTree; exact budget',3*BATCH+ROUNDS*BATCH,'training +',3*DEV,'fixed validation labels',flush=True)
    policies=(*POLICIES,'qwen') if a.controller=='live' else POLICIES
    with (a.out/'controller.jsonl').open('w') as log:
      for g in GENRES:
        for seed in ((111,) if a.profile=='pilot' else (111,112,113)):
          d=partitions(roots,g,seed);env=Environment(roots,d,seed)
          fold={'genre':g,'seed':seed,'data_ids':{t:{k:ids(v) for k,v in x.items()} for t,x in d.items()},'gold':{t:{k:labels(x[k]) for k in ('dev','test')} for t,x in d.items()},'runs':[]}
          for pol in policies:
            r=run_policy(env,pol,seed,a.model,log,{'genre':g,'seed':seed});fold['runs'].append(r)
            print(g,seed,pol,' '.join(r['actions']),'final',round(100*avg(r['steps'][-1]['test']),2),'dev',round(100*avg(r['steps'][-1]['dev']),2),flush=True)
          out['folds'].append(fold);write(a.out/'summary.json',out)
    out['aggregate']={}
    for pol in policies:
        runs=[r for f in out['folds'] for r in f['runs'] if r['policy']==pol]
        out['aggregate'][pol]={'curve':[S.mean(avg(r['steps'][i]['test']) for r in runs) for i in range(ROUNDS+1)],'dev_curve':[S.mean(avg(r['steps'][i]['dev']) for r in runs) for i in range(ROUNDS+1)],'actions':dict(C.Counter(t for r in runs for t in r['actions']))}
    out['complete']=True;write(a.out/'summary.json',out);print('FINAL',json.dumps(out['aggregate']),flush=True)
if __name__=='__main__':main()
