import json,sys,statistics as S
from collections import Counter
from pathlib import Path
s=json.loads(Path(sys.argv[1]).read_text())
for f in s['folds']:
 g=f['genre']; p=set(f['source_ids']['pos']);q=set(f['source_ids']['phrase'])
 assert len(p)==len(q)==256 and not p&q
 assert all(not x.startswith(g+':') for x in p|q)
 test=f['test_ids']; gold=f['test_gold']; assert len(test)==len(set(test))==480 and set(Counter(gold).values())=={80}
 assert all(x.startswith(g+':') for x in test)
 prev=set()
 for b,arms in f['results'].items():
  t=set(f['target_ids'][b]);assert len(t)==int(b) and prev<=t;prev=t
  assert all(not x.startswith(g+':') and x.rsplit(':',2)[0] not in p|q for x in t)
  for arm,v in arms.items():
   pr=v['predictions'];assert len(pr)==480
   assert abs(sum(a==b for a,b in zip(pr,gold))/480-v['balanced'])<1e-10
for b,arms in s['mean_balanced'].items():
 for arm,v in arms.items():assert abs(S.mean(f['results'][b][arm]['balanced'] for f in s['folds'])-v)<1e-10
print('AUDIT PASS',len(s['folds']),'fold-seeds;',len(s['folds'])*3*6*480,'predictions verified')
