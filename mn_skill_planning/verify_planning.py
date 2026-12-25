"""Recompute metrics, replay all decisions and verify offline oracle bounds."""
import argparse,json,random,math,hashlib
from pathlib import Path
from planning import *
from level4 import score
from run import features

def close(a,b):assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8),(a,b)
def check_state(s,d):
    n=0
    for t in NAMES:
        for part in ('dev','test'):
            gold=d[t][part]['gold'];p=s['predictions'][t][part]
            assert len(gold)==len(p)
            for k,v in score(gold,p).items():close(s[part][t][k],v)
            n+=len(p)
    return n

def main():
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);p.add_argument('--history',type=Path,required=True);a=p.parse_args()
    b=a.history.read_bytes();old=json.loads(b);s=json.loads(a.summary.read_text())
    assert s['complete'] and s['history_sha256']==hashlib.sha256(b).hexdigest()
    assert old['files']==s['files'] and s['arms']==list(ARMS)
    assert [f['genre'] for f in s['folds']]==list(GENRES)
    n=0
    for f,prior in zip(s['folds'],old['folds']):
        arch,tr=historical(prior);assert f['historical']==arch and f['transitions']==tr
        assert f['historical_unique_labels']==prior['historical_unique_labels']
        assert [e['seed'] for e in f['episodes']]==list(EVAL_SEEDS)
        for e,pe in zip(f['episodes'],prior['evaluation']):
            assert e['data']==pe['data']
            d=e['data'];assert [r['policy'] for r in e['runs']]==list(ARMS)
            seen={}
            for r in e['runs']:
                assert len(r['steps'])==ROUNDS+1 and len(r['history'])==len(r['actions'])==len(r['plans'])==ROUNDS
                c=INITIAL;hist=[];online=[];rng=random.Random(r['seed'])
                assert r['seed']==e['seed']+700
                for i,step in enumerate(r['steps']):
                    assert state(step)==c and sum(c)==len(NAMES)+i
                    if c in seen:assert seen[c]==step
                    else:seen[c]=step
                    n+=check_state(step,d)
                    if i==ROUNDS:break
                    v=view(step,hist,i)
                    if r['policy'] in OLD:t=choose(r['policy'],v,rng,tr,online);assert r['plans'][i] is None
                    else:
                        t,plan=planned_action(r['policy'],r['steps'][:i+1],arch)
                        actual=r['plans'][i]
                        assert actual['target']==plan['target'] and actual['horizon']==plan['horizon']
                        close(actual['predicted_gain_pp'],plan['predicted_gain_pp'])
                    assert t==r['actions'][i]==r['history'][i]['action']
                    gain=avg(r['steps'][i+1]['dev'])-avg(step['dev']);close(gain,r['history'][i]['dev_gain'])
                    hist.append(dict(action=t,dev_gain=gain));online.append(dict(action=t,features=features(v,t),reward=gain))
                    c=advance(c,NAMES.index(t))
            terminal=e['terminal'];assert [state(x) for x in terminal]==moves(INITIAL,ROUNDS)
            for x in terminal:
                if state(x) in seen:assert x==seen[state(x)]
                n+=check_state(x,d)
            for k,part in [('oracle_dev','dev'),('oracle_test','test')]:
                assert e[k]==max(range(len(terminal)),key=lambda i:avg(terminal[i][part]))
    original=s['aggregate'];report(s)
    for p,v in original.items():
        close(v['final'],s['aggregate'][p]['final'])
        if 'test_curve' in v:np.testing.assert_allclose(v['test_curve'],s['aggregate'][p]['test_curve'],atol=1e-9)
    print('AUDIT PASS:',len(s['folds'])*len(EVAL_SEEDS),'fold-seeds;',n,'recorded prediction entries; choices and all terminal bounds replayed.')
if __name__=='__main__':main()
