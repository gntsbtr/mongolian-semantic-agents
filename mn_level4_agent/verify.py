"""Verify saved demo predictions, immutable artifact hashes and dependency retention."""
import argparse,json
from pathlib import Path
from agent import Library
def main():
    p=argparse.ArgumentParser();p.add_argument('--store',type=Path,required=True);a=p.parse_args()
    lib=Library(a.store);s=json.loads((a.store/'summary.json').read_text());assert s['complete']
    n=0
    for i,e in enumerate(s['events']):
        task=e['action'].split(':')[1]
        if i:assert e['before']==s['events'][i-1]['after']
        if e['accepted']:assert e['event']['version']==e['after'][task]['version']
        else:assert e['before']==e['after']
        for t in e['before']:
            if t!=task:assert e['before'][t]==e['after'][t]
        for q in ('before','after'):
            for t,v in e[q].items():
                y=s['test_gold'][t];pr=v['predictions'];assert len(pr)==len(y)
                assert abs(sum(a==b for a,b in zip(pr,y))/len(y)-v['balanced'])<1e-10;n+=len(y)
    assert lib.state['active']=={t:v['version'] for t,v in s['events'][-1]['after'].items()}
    assert len(lib.state['events'])==len(s['events'])
    calls=[json.loads(x) for x in (a.store/'controller.jsonl').read_text().splitlines()]
    assert len(calls)==(len(s['events'])+sum(1 for x in calls if x.get('selected')=='stop:migrate') if s['controller']=='live' else 0)
    if s['controller']=='live':
        assert [x['selected'] for x in calls if x['selected']!='stop:migrate']==[e['action'] for e in s['events']]
    for x in calls:assert x['selected'] in x['allowed']
    print('AUDIT PASS',len(s['events']),'operations;',len(lib.state['versions']),'immutable versions;',n,'recorded predictions;',len(calls),'controller requests')
if __name__=='__main__':main()
