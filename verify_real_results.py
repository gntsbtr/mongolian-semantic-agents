import json
from pathlib import Path
from collections import Counter
from statistics import mean
p=Path(__file__).parent/'results/real'
def load(n):return json.loads((p/n).read_text())
old=load('pilot_predictions.json'); off=load('offline_predictions.json'); final=load('high_budget_predictions.json'); s=load('high_budget_summary.json'); manifest=load('feedback_manifest.json'); full=load('full_offline.json'); counts=load('extraction_counts.json')
assert sum(v['trees'] for v in counts.values())==6099
assert sum(sum(v['labels'].values()) for v in counts.values())==32096
ref={(x['id'],x['arm']):x for x in old}; assert len(ref)==len(old)==840
lookup={x['id']:x for x in off};assert len(lookup)==len(off)==len(final)==120
assert len({x['id'] for x in final})==120
assert set(lookup)=={x['id'] for x in final}
for x in final:
 i=x['id']; assert x['gold']==lookup[i]['gold']==ref[i,'qwen']['gold']; assert x['structured_384']==lookup[i]['predictions']['384']
 for b in (6,24):assert lookup[i]['predictions'][str(b)]==ref[i,f'structured_{b}']['prediction']
for arm in {x['arm'] for x in old}:assert sum(x['prediction']==x['gold'] for x in old if x['arm']==arm)==round(s['results'][arm]['accuracy']*120)
for b in (6,24,96,384):assert sum(x['predictions'][str(b)]==x['gold'] for x in off)==round(s['results'][f'structured_{b}']['accuracy']*120)
assert sum(x['prediction']==x['gold'] for x in final)==59
for g,sets in manifest['feedback_ids'].items():
 prev=set()
 for b in (6,24,96,384):
  ids=set(sets[str(b)]);assert len(ids)==b and prev<=ids and all(not i.startswith(g+':') for i in ids);prev=ids
for g,arms in full.items():
 for arm,v in arms.items():
  cm=v['confusion'];assert sum(sum(row.values()) for row in cm.values())==v['n'];assert abs(mean(row[k]/sum(row.values()) for k,row in cm.items())-v['balanced'])<1e-9
print('PASS: 840 pilot outcomes, 480 structured outcomes, 120 final outcomes, nested feedback and full offline confusion matrices')
