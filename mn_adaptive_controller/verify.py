"""Audit saved transitions, decisions, split boundaries and recorded test predictions."""
import argparse,json,math,random
from pathlib import Path
from run import *

def close(a,b):assert math.isclose(a,b,abs_tol=1e-9,rel_tol=1e-9),(a,b)
def roots_from(e,k):
    return {i.rsplit(':',2)[0] for t in NAMES for i in e['data'][t][k]['ids']}
def check_episode(e,archive,genre,meta):
    d=e['data'];n=0
    groups=[set(i.rsplit(':',2)[0] for i in d[t][k]['ids']) for t in NAMES for k in ('queue','dev')]
    assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
    assert all(not i.startswith(genre+':') for q in groups for i in q)
    test=roots_from(e,'test')
    assert all(i.startswith(genre+':') for i in test) and not set.union(*groups)&test
    assert bool(test)!=meta
    for t in NAMES:
        for k,size in [('queue',168),('dev',96),('test',0 if meta else TEST_PER_CLASS*len(TASKS[t]))]:
            q=d[t][k];assert len(q['ids'])==len(q['gold'])==size
            assert len(set(q['ids']))==size
            if size:assert set(C.Counter(q['gold']).values())=={size//len(TASKS[t])}
    assert len(e['runs'])==(META_ROLLOUTS if meta else len(POLICIES))
    assert all(r['policy']=='random' for r in e['runs']) if meta else [r['policy'] for r in e['runs']]==list(POLICIES)
    for r in e['runs']:
        steps=r['steps'];assert len(steps)==ROUNDS+1 and steps[0]==e['runs'][0]['steps'][0]
        assert len(r['transitions'])==len(r['history'])==len(r['actions'])==ROUNDS
        counts=dict.fromkeys(NAMES,1);rng=random.Random(r['seed']);history=[];online=[]
        for i,s in enumerate(steps):
            assert s['counts']==counts and sum(counts.values())*BATCH==(3+i)*BATCH
            for t in NAMES:
                for k in ('dev',) if meta else ('dev','test'):
                    y=d[t][k]['gold'];p=s['predictions'][t][k];assert len(y)==len(p)
                    computed=score(y,p)
                    for key in computed:close(computed[key],s[k][t][key])
                    n+=len(p)
            if i==ROUNDS:break
            v=view(s,history,i);a=choose(r['policy'],v,rng,archive,online)
            assert a==r['actions'][i]
            tr=r['transitions'][i];assert tr['action']==a
            np.testing.assert_allclose(tr['features'],features(v,a),atol=1e-10)
            gain=avg(steps[i+1]['dev'])-avg(s['dev']);close(tr['reward'],gain)
            assert r['history'][i]['action']==a;close(r['history'][i]['dev_gain'],gain)
            counts[a]+=1;history.append(r['history'][i]);online.append(tr)
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);a=p.parse_args();s=json.loads(a.summary.read_text())
    assert s['complete'] and [f['genre'] for f in s['folds']]==list(GENRES)
    n=0
    for f in s['folds']:
        g=f['genre'];m=f['meta'];e=f['evaluation'];assert len(m)==META_EPISODES and [q['seed'] for q in e]==list(EVAL_SEEDS)
        mr=set.union(*(roots_from(q,k) for q in m for k in ('queue','dev')))
        er=set.union(*(roots_from(q,k) for q in e for k in ('queue','dev','test')))
        assert not mr&er
        archive=[]
        for q in m:
            n+=check_episode(q,[],g,True)
            for r in q['runs']:archive+=r['transitions']
        assert len(archive)==META_EPISODES*META_ROLLOUTS*ROUNDS
        assert costs(m)==f['historical_unique_labels']
        for q in e:n+=check_episode(q,archive,g,False)
    for pol in POLICIES:
        rr=[r for f in s['folds'] for e in f['evaluation'] for r in e['runs'] if r['policy']==pol]
        for i in range(ROUNDS+1):
            for part in ('dev','test'):close(s['aggregate'][pol][part+'_curve'][i],S.mean(avg(r['steps'][i][part]) for r in rr))
    print('AUDIT PASS:',len(s['folds'])*len(EVAL_SEEDS),'evaluation fold-seeds;',n,'recorded predictions including repeats; decisions and reward updates replayed.')
if __name__=='__main__':main()
