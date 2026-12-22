import json,sys,statistics as S
from collections import Counter
s=json.load(open(sys.argv[1]));n=0
for r in s['folds']:
 g=r['genre']; groups=[set(v) for v in r['source_roots'].values()]+[{v.rsplit(':',2)[0] for v in r[k]} for k in ('train_ids','dev_ids','test_ids')]
 assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
 assert all(v.startswith(g+':') for v in groups[-1]);assert all(not v.startswith(g+':') for q in groups[:-1] for v in q)
 assert set(Counter(r['test_gold']).values())=={30}
 for b,v in r['results'].items():
  arms=v['arms']; winner=max(arms,key=lambda k:(arms[k]['dev']['balanced'],-(0 if k=='raw' else 2 if k=='both' else 1)))
  assert v['chosen']==(winner if arms[winner]['dev']['balanced']-arms['raw']['dev']['balanced']>=.02 else 'raw')
  for arm,a in arms.items():
   p=a['predictions'];y=r['test_gold'];assert len(p)==len(y);assert abs(sum(x==z for x,z in zip(p,y))/len(y)-a['test']['balanced'])<1e-9;n+=len(p)
for k,v in s['aggregates'].items():
 t,b=k.split(':');rows=[r['results'][b] for r in s['folds'] if r['target']==t]
 for arm in ('raw','both','chosen','oracle'):
  assert abs(S.mean(r['arms'][r[arm] if arm in ('chosen','oracle') else arm]['test']['balanced'] for r in rows)-v[arm])<1e-9
print('AUDIT PASS',len(s['folds']),'task-fold-seeds;',n,'predictions')
