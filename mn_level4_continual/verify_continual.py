import sys,json,statistics as S
from pathlib import Path
from collections import Counter
s=json.loads(Path(sys.argv[1]).read_text());n=0
def check(v,y):
 global n
 p=v['predictions'];assert len(p)==len(y);assert abs(sum(a==b for a,b in zip(p,y))/len(y)-v['balanced'])<1e-9;n+=len(p)
for r in s['folds']:
 g=r['genre'];groups=[{v.rsplit(':',2)[0] for v in q} for typ in ('train_ids','rev_ids') for q in r[typ].values()]+[set(v.rsplit(':',2)[0] for q in r['test_ids'].values() for v in q)]
 assert all(not groups[i]&groups[j] for i in range(len(groups)) for j in range(i))
 assert all(i.startswith(g+':') for i in groups[-1]);assert all(not i.startswith(g+':') for q in groups[:-1] for i in q)
 assert r['labels_total']==sum(map(len,r['train_ids'].values()))
 assert r['revision_labels']==len(r['rev_ids'][r['order'][0]])
 for i,x in enumerate(r['stages']):
  t=x['task'];assert t==r['order'][i] and list(x['parents'])==r['order'][:i]
  y=r['gold'][t];assert set(Counter(y).values())=={30}
  assert len(r['train_ids'][t])==len(set(r['train_ids'][t]))==r['labels_per_class']*len(Counter(y))
  for k in ('independent','reused','shuffled'):check(x[k],y)
  if i==0:
   assert x['independent']['predictions']==x['reused']['predictions']==x['shuffled']['predictions']
  for k,v in r['revision'][t].items():check(v,y)
  assert r['revision'][t]['before' if not i else 'pinned']['predictions']==x['reused']['predictions']
for b,v in s['aggregates'].items():
 rows=[r for r in s['folds'] if r['labels_per_class']==int(b)]
 for i in range(3):
  for k in ('independent','reused','shuffled'):assert abs(S.mean(r['stages'][i][k]['balanced'] for r in rows)-v[str(i+1)][k])<1e-9
print('AUDIT PASS',len(s['folds']),'order-fold-seeds/budgets;',n,'recorded predictions (including repeated snapshots)')
