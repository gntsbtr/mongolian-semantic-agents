import argparse,json,collections as C,statistics as S
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('summary',type=Path);a=p.parse_args()
 d=json.loads(a.summary.read_text());assert d['complete']
 expected={(g,s,b) for g in ('literary','newspaper','official','scientific') for s in d['seeds'] for b in d['source_budgets']}
 seen=set();n=0
 for f in d['folds']:
  g,s,b=f['genre'],f['seed'],f['source_budget_per_skill'];assert (g,s,b) not in seen;seen.add((g,s,b))
  for key in ('case','segment'):assert len(set(f['source_ids'][key]))==b
  for t,r in f['tasks'].items():
   gold=r['gold'];assert len(r['test_ids'])==len(gold) and len(set(r['test_ids']))==len(gold)
   assert len(set(C.Counter(gold).values()))==1 and set(C.Counter(gold).values())=={30}
   assert all(v.startswith(g+':') for v in r['test_ids']);old=set()
   for b in sorted(map(int,r['budgets'])):
    q=r['budgets'][str(b)];train=set(q['train_ids']);assert len(train)==b and old<=train and not train&set(r['test_ids'])
    assert all(not v.startswith(g+':') for v in train);old=train
    for arm,v in q['arms'].items():
     pred=v['predictions'];assert len(pred)==len(gold)
     assert abs(sum(x==y for x,y in zip(pred,gold))/len(gold)-v['balanced'])<1e-9;n+=len(gold)
 assert expected==seen
 for sb,bs in d['means'].items():
  for b,ts in bs.items():
   for t,arms in ts.items():
    for arm,val in arms.items():
     assert abs(val-S.mean(f['tasks'][t]['budgets'][b]['arms'][arm]['balanced'] for f in d['folds'] if f['source_budget_per_skill']==int(sb)))<1e-9
 print('AUDIT PASS',len(seen),'fold-seed-source-budget combinations;',n,'recorded predictions')
if __name__=='__main__':main()
