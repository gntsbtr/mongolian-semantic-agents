import argparse,json,statistics as S
from collections import Counter
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('summary',type=Path);p.add_argument('--summary-only',action='store_true');a=p.parse_args()
    s=json.loads(a.summary.read_text());assert s['complete'];n=0;expected_calls=[]
    for f in s['folds']:
        g=f['genre'];d=f['data_ids'];groups=[{v.rsplit(':',2)[0] for v in x[k]} for x in d.values() for k in ('queue','dev')]+[set.union(*({v.rsplit(':',2)[0] for v in x['test']} for x in d.values()))]
        assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
        assert all(v.startswith(g+':') for v in groups[-1]) and all(not v.startswith(g+':') for q in groups[:-1] for v in q)
        for x in d.values():assert len(x['queue'])==168 and len(x['dev'])==96
        initial=f['runs'][0]['steps'][0]
        for r in f['runs']:
            assert r['steps'][0]==initial and len(r['actions'])==s['rounds'] and len(r['steps'])==s['rounds']+1
            state=dict.fromkeys(d,1);history=[]
            for j,step in enumerate(r['steps']):
                assert step['counts']==state
                assert sum(state.values())*s['batch']==s['initial_labels']+j*s['batch']
                for t in d:
                    for k in ('dev','test'):
                        y=f['gold'][t][k];pred=step['predictions'][t][k]
                        assert len(pred)==len(y);assert len(set(Counter(y).values()))==1
                        assert abs(sum(x==z for x,z in zip(y,pred))/len(y)-step[k][t]['balanced'])<1e-9;n+=len(y)
                if j<s['rounds']:
                    action=r['actions'][j];assert action in state
                    if r['policy']=='qwen':
                        expected_calls.append(({'context':{'genre':g,'seed':f['seed']},'remaining_batches':s['rounds']-j,'batch_cost':s['batch'],'counts':dict(state),'dev':step['dev'],'uncertainty':step['uncertainty'],'history':history.copy(),'allowed':[t for t in state if state[t]<s['rounds']+1]},action))
                    state[action]+=1
                    gain=S.mean(v['balanced'] for v in r['steps'][j+1]['dev'].values())-S.mean(v['balanced'] for v in step['dev'].values())
                    assert abs(gain-r['history'][j]['dev_gain'])<1e-10 and r['history'][j]['action']==action
                    history.append(r['history'][j])
    for pol,v in s['aggregate'].items():
        runs=[r for f in s['folds'] for r in f['runs'] if r['policy']==pol]
        for j in range(s['rounds']+1):
            for key,metric in [('curve','test'),('dev_curve','dev')]:
                assert abs(v[key][j]-S.mean(S.mean(q['balanced'] for q in r['steps'][j][metric].values()) for r in runs))<1e-9
    if a.summary_only:
        print('SUMMARY AUDIT PASS',len(s['folds']),'fold-seeds;',n,'prediction entries;',len(expected_calls),'expected live calls (raw log not checked)');return
    calls=[json.loads(x) for x in (a.summary.parent/'controller.jsonl').read_text().splitlines()]
    assert len(calls)==len(expected_calls)
    for c,(view,act) in zip(calls,expected_calls):
        assert c['view']==view and c['selected']==act and json.loads(c['request']['messages'][1]['content'])==view
    print('AUDIT PASS',len(s['folds']),'fold-seeds;',n,'recorded validation/test prediction entries;',len(calls),'live controller requests')
if __name__=='__main__':main()
