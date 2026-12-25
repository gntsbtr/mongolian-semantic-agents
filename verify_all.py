"""Offline recorded-evidence audit; not fresh model inference."""
import sys, subprocess, json, statistics as S, hashlib, gzip, shutil, tempfile
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads((ROOT/p).read_text())
def call(*args):
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
def check_agents():
    n=0; pair=[]
    for name in ('rules','live'):
        d=read(f'results/level4/agent_{name}.json');assert d['complete']
        for i,e in enumerate(d['events']):
            t=e['action'].split(':')[1]
            if i:assert e['before']==d['events'][i-1]['after']
            if e['accepted']:assert e['event']['version']==e['after'][t]['version']
            else:assert e['before']==e['after']
            for k in e['before']:
                if k!=t:assert e['before'][k]==e['after'][k]
            for side in ('before','after'):
                for k,v in e[side].items():
                    gold=d['test_gold'][k];p=v['predictions'];assert len(p)==len(gold)
                    assert set(Counter(gold).values())=={30}
                    assert abs(sum(x==y for x,y in zip(p,gold))/len(gold)-v['balanced'])<1e-9;n+=len(p)
        pair.append(d)
    calls=[json.loads(line) for line in (ROOT/'results/level4/agent_controller.jsonl').read_text().splitlines()]
    assert [c['selected'] for c in calls if c['selected']!='stop:migrate']==[e['action'] for e in pair[1]['events']]
    for c in calls:
        assert c['selected'] in c['allowed'] and json.loads(c['raw'])['action']==c['selected']
    assert pair[0]['test_ids']==pair[1]['test_ids'] and pair[0]['test_gold']==pair[1]['test_gold']
    assert pair[0]['events']==pair[1]['events']
    print('AGENT SUMMARY AUDIT PASS',n,'recorded predictions;',len(calls),'live requests; no trained store provided')
def check_cross():
    full=read('results/cross_corpus/full.json');pilot=read('results/cross_corpus/pilot.json')
    assert full['audit']==read('results/cross_corpus/audit.json')==pilot['audit']
    q={(f['genre'],f['seed'],f['source_budget_per_skill']):f for f in full['folds']}
    assert all(f==q[f['genre'],f['seed'],f['source_budget_per_skill']] for f in pilot['folds'])
    print('CROSS-CORPUS pilot exactly reproduced; source audit record matches')
def check_hashes():
    for line in (ROOT/"results/SHA256SUMS").read_text().splitlines():
        h, path = line.split(maxsplit=1)
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest() == h, path
    print("RESULT FILE HASHES PASS", flush=True)
def main():
    check_hashes()
    call('verify_results.py');call('verify_real_results.py')
    call('mn_level4/verify.py','results/level4/transfer_full.json')
    call('mn_level4_controller/verify_controller.py','results/level4/selection_full.json')
    call('mn_level4_continual/verify_continual.py','results/level4/continual_full.json')
    check_agents()
    call('mn_level4_budget/verify.py','results/level4/budget_live.json','--summary-only')
    call('mn_cross_corpus/verify.py','results/cross_corpus/full.json')
    check_cross()
    with tempfile.TemporaryDirectory(prefix="mn_v4_audit_") as tmp:
        paths=[]
        for name in ("adaptive_full","planning_full","discovery_full"):
            dst=Path(tmp)/(name+".json")
            with gzip.open(ROOT/"results"/"learning_control"/(name+".json.gz"),"rb") as src, dst.open("wb") as target:
                shutil.copyfileobj(src,target)
            paths.append(str(dst))
        call("mn_adaptive_controller/verify.py",paths[0])
        call("mn_skill_planning/verify_planning.py",paths[1],"--history",paths[0])
        call("mn_skill_discovery/verify.py",paths[2])
    print('ALL ARCHIVED RESULT CHECKS PASSED (not a fresh inference or training audit)')
if __name__=='__main__':main()
