from pathlib import Path
import json,tempfile
from hybrid import run,workload
from offline import make_test,ROOT
class Mock:
 actual=0;cached=0
 def request(self,system,user,fmt,max_tokens):
  self.actual+=1
  assert set(user['input'])=={'sentence','candidate_spans'}
  assert set(user['fields'])=={'agent','recipient','theme'}
  return {'agent':'A','recipient':'B','theme':'C'},{'prompt_tokens':1,'output_tokens':1}
rows=workload(make_test(),'pilot')
assert len(rows)==40 and len({r['group'] for r in rows})==8
with tempfile.TemporaryDirectory() as t:
 a=run(Mock(),rows,json.loads((ROOT/'feedback.json').read_text()),Path(t))
 assert a['actual_calls']==240
 assert len(a['groups']['all'])==8
 assert a['groups']['all']['hybrid_updated']['n']==40
print('MOCK PASS; not inference results')
