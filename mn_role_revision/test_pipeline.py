"""Mock only; no live model or empirical evidence."""
import tempfile
from pathlib import Path
from experiment import make_data, audit, run
d=make_data();audit(d)
lookup={c['sentence']:c['gold'] for rr in d.values() for c in rr}
class Mock:
    actual=0;cached=0
    def request(self,system,user,fmt,max_tokens):
        self.actual+=1
        if 'note' in fmt['properties']:
            if 'contrast_groups' in user:return {'note':'Mock actionable contrast rule'},{}
            return {'note':user['previous_note']},{}
        pred=dict(lookup[user['input']['sentence']])
        if user.get('memory',{}).get('learned_procedure')!='Mock actionable contrast rule':
            pred={'agent':'A','recipient':'B','theme':'C'}
        return pred,{}
with tempfile.TemporaryDirectory() as tmp:
    s=run(Mock(),d,Path(tmp))
    assert s['accepted']=={'generic':False,'contrastive':True}
    assert s['test']['contrastive_revision']['exact']==36
    assert s['test']['contrastive_revision']['complete_blocks']==6
print('MOCK PIPELINE PASS')
