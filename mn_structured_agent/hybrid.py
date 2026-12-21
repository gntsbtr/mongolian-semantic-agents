"""Run matched LLM memory comparisons with frozen structured memory."""
import argparse,json,urllib.request
from pathlib import Path
from offline import make_test,train,ROOT
from run import Ollama,predict,save,dumps,digest
def workload(rows,profile):
 if profile=='full':return rows
 # One of two blocks and one swap per group, all five word-order / marking cells.
 return [r for r in rows if r['block']==f"{r['group']}-{r['group']%2}" and r['swap']==(r['group']//2)%2]
def run(api,rows,feedback,path):
 src=feedback['source'];updated=src+feedback['challenge']
 mi=train('combined',src);mu=train('combined',updated)
 arms=['qwen_no_memory','qwen_prior_note','qwen_episodic_initial','qwen_episodic_updated','hybrid_initial','hybrid_updated','structured_initial','structured_updated']
 records=[]
 for i,row in enumerate(rows):
  x={'sentence':row['input']['sentence'],'spans':row['input']['candidate_spans']}
  pi,ci=mi.predict(row);pu,cu=mu.predict(row)
  def advice(p,c):
   return {'structured_candidate':p,'score_gap_unscaled':round(c,5),'instruction':'A separately learned structured memory proposes this assignment. It can be wrong; verify it against the sentence and return your own best assignment.'}
  mems=[None,{'learned_procedure':feedback['prior_note']},{'examples':src},{'examples':updated},advice(pi,ci),advice(pu,cu)]
  rec={'id':row['id'],'group':row['group'],'order':row['order'],'marked':row['marked'],'gold':row['gold'],'arms':{}}
  for arm,mem in zip(arms,mems):
   p,m=predict(api,x,'roles',mem)
   rec['arms'][arm]={'prediction':p,'correct':int(p==row['gold']),'valid':bool(p),'metrics':m}
  for arm,p in zip(arms[6:],(pi,pu)):
   rec['arms'][arm]={'prediction':p,'correct':int(p==row['gold']),'valid':True,'metrics':{}}
  records.append(rec);save(path/'evaluation.json',records)
  print(f'EVAL {i+1}/{len(rows)} | '+' | '.join(f"{a}={sum(r['arms'][a]['correct'] for r in records)}" for a in arms),flush=True)
 def aggregate(rr,a):
  return {'n':len(rr),'correct':sum(r['arms'][a]['correct'] for r in rr),'valid':sum(r['arms'][a]['valid'] for r in rr),'prompt_tokens':sum(r['arms'][a]['metrics'].get('prompt_tokens') or 0 for r in rr)}
 groups={'all':records,'marked':[r for r in records if r['marked']],'unmarked':[r for r in records if not r['marked']]}
 groups.update({o:[r for r in records if r['order']==o] for o in ('SRO','RSO','OSR')})
 groups.update({f'lexical_{g}':[r for r in records if r['group']==g] for g in range(8)})
 pairs=[('hybrid_updated','hybrid_initial'),('qwen_episodic_updated','qwen_episodic_initial'),('hybrid_updated','qwen_episodic_updated'),('hybrid_updated','structured_updated'),('hybrid_updated','qwen_no_memory')]
 summary={'groups':{g:{a:aggregate(rr,a) for a in arms} for g,rr in groups.items()},'paired':{},'actual_calls':api.actual,'cache_hits':api.cached}
 for a,b in pairs:
  ac=[r['arms'][a]['correct'] for r in records];bc=[r['arms'][b]['correct'] for r in records]
  summary['paired'][a+'_vs_'+b]={'improved':sum(x>y for x,y in zip(ac,bc)),'regressed':sum(x<y for x,y in zip(ac,bc)),'delta_pp':100*(sum(ac)-sum(bc))/len(rows)}
 save(path/'summary.json',summary)
 print('FINAL',json.dumps(summary['groups']['all'],indent=2));print('PAIRED',json.dumps(summary['paired'],indent=2))
 return summary
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',default='qwen3:4b');p.add_argument('--profile',choices=['pilot','full'],default='pilot');p.add_argument('--ollama',default='http://127.0.0.1:11434');p.add_argument('--run-tag',default='default');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
 allrows=make_test();assert dumps(allrows)==dumps(json.loads((ROOT/'dataset.json').read_text()))
 rows=workload(allrows,a.profile);assert len(rows)==(40 if a.profile=='pilot' else 160)
 feedback=json.loads((ROOT/'feedback.json').read_text())
 print(f'PREFLIGHT PASS: {len(rows)} fixed test items, 8 separate lexical groups, 4 initial and 12 new feedback examples, six LLM arms.',flush=True)
 if a.preflight_only:return
 with urllib.request.urlopen(a.ollama.rstrip('/')+'/api/tags',timeout=10) as resp:tags=json.load(resp)
 model=next((m for m in tags['models'] if m['name']==a.model),None)
 if model is None:raise SystemExit('Model missing: '+a.model)
 manifest={'model':a.model,'model_digest':model.get('digest'),'profile':a.profile,'url':a.ollama,'tag':a.run_tag,'data_hash':digest(dumps(rows)+dumps(feedback)),'code_hash':digest(''.join((ROOT/f).read_text() for f in ['offline.py','hybrid.py','run.py','benchmark.py']))}
 path=ROOT/'runs'/digest(dumps(manifest))[:16];path.mkdir(parents=True,exist_ok=True);save(path/'manifest.json',manifest)
 print('Results:',path,flush=True);run(Ollama(a.ollama,a.model,path),rows,feedback,path)
if __name__=='__main__':main()
