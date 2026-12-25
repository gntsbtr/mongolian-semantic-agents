"""Offline audit: data boundaries, candidate proposals, gates, final predictions."""
import argparse,json,math
from pathlib import Path
from discover import *

def close(a,b):assert math.isclose(a,b,rel_tol=1e-8,abs_tol=1e-8),(a,b)
def metrics(gold,pred,stored):
    assert len(gold)==len(pred)
    for k,v in score(gold,pred).items():close(v,stored[k])
def main():
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);a=p.parse_args();s=json.loads(a.summary.read_text())
    assert s['complete'] and s['groups']==list(CANDIDATES) and s['arms']==list(ARMS)
    assert [(f['genre'],f['seed']) for f in s['folds']]==[(g,k) for g in GENRES for k in SEEDS]
    n=0
    expected={'source':(384,POS_CLASSES),'role_train':(96,ROLES),'proposal':(96,ROLES),'gate':(96,ROLES),
              'phrase_train':(96,PHRASE_CLASSES),'role_test':(180,ROLES),'phrase_test':(120,PHRASE_CLASSES)}
    for f in s['folds']:
        d=f['data'];g=f['genre'];roots={}
        for k,(size,classes) in expected.items():
            q=d[k];assert len(q['ids'])==len(q['gold'])==size and len(set(q['ids']))==size
            assert C.Counter(q['gold'])=={c:size//len(classes) for c in classes}
            roots[k]={i.rsplit(':',2)[0] for i in q['ids']}
            assert all(i.startswith(g+':') == k.endswith('_test') for i in roots[k])
        groups=[roots[k] for k in expected if not k.endswith('_test')]+[roots['role_test']|roots['phrase_test']]
        assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
        z=np.array(f['proposal_pos']);assert z.shape==(96,6) and np.isfinite(z).all() and (z>=0).all()
        np.testing.assert_allclose(z.sum(axis=1),1,atol=1e-6)
        pos=f['results']['pos']
        for pol,r in f['results'].items():
            selected=[];attempted=set();rng=random.Random(f['seed']+5000);previous_gate=None
            assert len(r['events'])==(ROUNDS if pol in POLS else 0)
            for e in r['events']:
                assert e['before']==selected
                pred=e['proposal_predictions'];gate=e['gate_predictions'];assert len(pred)==len(gate)==96
                assert set(pred)<=set(ROLES) and set(gate)<=set(ROLES)
                if previous_gate is not None:assert previous_gate==gate
                choices,ranks=propose(pol,d['proposal']['gold'],pred,z,[c for c in CANDIDATES if c not in attempted],rng)
                assert choices==e['choices']==[q['group'] for q in e['trials']]
                if ranks is None:assert e['candidate_scores'] is None
                else:
                    assert set(ranks)==set(e['candidate_scores'])
                    for k,v in ranks.items():close(v,e['candidate_scores'][k])
                base=score(d['gate']['gold'],gate)['balanced'];close(base,e['gate_before'])
                for trial in e['trials']:
                    assert len(trial['predictions'])==96
                    assert set(trial['predictions'])<=set(ROLES)
                    close(trial['balanced'],score(d['gate']['gold'],trial['predictions'])['balanced'])
                    n+=96
                best=max(e['trials'],key=lambda x:x['balanced']);gain=best['balanced']-base;close(gain,e['gain'])
                accepted=best['group'] if gain+1e-12>=MARGIN else None
                assert accepted==e['accepted']
                if accepted:selected.append(accepted)
                previous_gate=best['predictions'] if accepted else gate
                attempted.update(choices);n+=192
            assert r['selected']==selected
            for k in ('role_test','phrase_test'):
                v=r['final'][k];metrics(d[k]['gold'],v['predictions'],v);n+=len(v['predictions'])
                if pol in POLS and not selected:assert pos['final'][k]==v
    original=s['aggregate'];report(s)
    for pol,v in original.items():
        for k,x in v.items():close(x,s['aggregate'][pol][k])
    print('AUDIT PASS:',len(s['folds']),'fold-seeds;',n,'recorded prediction entries; proposals and gates replayed.')
if __name__=='__main__':main()
