import json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
load=lambda p:json.loads((ROOT/p).read_text())
for stage in ('semantic','hybrid'):
 s=load(f'results/{stage}/summary.json')['groups']['all']; rows=load(f'results/{stage}/evaluation.json')
 for a,v in s.items():
  assert len(rows)==v['n']; assert sum(r['arms'][a]['prediction']==r['gold'] for r in rows)==v.get('exact',v.get('correct'))
  for r in rows: assert int(r['arms'][a]['prediction']==r['gold'])==r['arms'][a].get('exact',r['arms'][a].get('correct'))
 print(stage, 'PASS',len(rows)*len(s),'recorded outcomes')
s=load('results/revision/summary.json')['test']; rows=load('results/revision/evaluation.json')
for a,v in s.items():
 assert len(rows[a])==v['n']; assert sum(r['prediction']==r['gold'] for r in rows[a])==v['exact']
print('revision PASS',sum(len(rows[a]) for a in s),'recorded outcomes')
import sys
sys.path.insert(0,str(ROOT/'mn_structured_agent'))
from offline import make_test,train,assess
f=load('mn_structured_agent/feedback.json'); s=load('mn_structured_agent/summary.json')['results']; test=make_test(); assert test==load('mn_structured_agent/dataset.json')
for mode in ('position','suffix','combined'):
 for stage,examples in [('initial',f['source']),('updated',f['source']+f['challenge'])]:
  a=mode+'_'+stage; actual,records=assess(train(mode,examples),test); assert json.loads(json.dumps(actual))==s[a]; assert records==load('mn_structured_agent/predictions.json')[a]
print('offline PASS 960 recomputed outcomes')
