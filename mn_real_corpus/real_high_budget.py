"""High-budget follow-up; copy into existing mn_real_corpus directory."""
import argparse,collections,json,hashlib,urllib.request
from pathlib import Path
from corpus_v2 import extract,sample,Learner,metrics,public,LABELS,GENRES
from run import Ollama,save,digest,dumps
ROOT=Path(__file__).resolve().parent
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--data',type=Path,default=ROOT/'montree_data')
 p.add_argument('--mode',choices=['offline','pilot'],default='offline')
 p.add_argument('--model',default='qwen3:4b')
 p.add_argument('--run-tag',default='default')
 a=p.parse_args()
 ref=json.loads((ROOT/'reference_evaluation.json').read_text())
 ref_by=collections.defaultdict(dict)
 for r in ref:
  assert r['arm'] not in ref_by[r['id']]
  ref_by[r['id']][r['arm']]=r
 assert len(ref_by)==120 and len(ref)==840
 rows,counts=extract(a.data)
 assert len(rows)==32096 and len(counts)==4, 'Corpus extraction changed; stop and send counts'
 assert len({r['id'] for r in rows})==len(rows)
 lookup={r['id']:r for r in rows}
 slices={};planned=[]
 for g in GENRES:
  train=[r for r in rows if r['genre']!=g]
  test=sample([r for r in rows if r['genre']==g],5,91)
  assert len(test)==30
  assert {r['id'] for r in test}=={i for i in ref_by if i.startswith(g+':')},'Test identity mismatch'
  assert all(r['gold']==ref_by[r['id']]['qwen']['gold'] for r in test)
  assert not {r['root'] for r in train}&{r['root'] for r in test}
  snapshots={k:sample(train,k//6,71) for k in (6,24,96,384)}
  assert all(len(rs)==k for k,rs in snapshots.items())
  assert all(set(x['id'] for x in snapshots[k])<=set(x['id'] for x in snapshots[l]) for k,l in ((6,24),(24,96),(96,384)))
  models={k:Learner('combined',rs) for k,rs in snapshots.items()}
  for r in test:
   i=r['id'];pr={k:m.predict(r) for k,m in models.items()}
   assert pr[6]==ref_by[i]['structured_6']['prediction'] and pr[24]==ref_by[i]['structured_24']['prediction'],f'Previous predictions not reproduced: {i}'
   planned.append({'id':i,'genre':g,'gold':r['gold'],'predictions':{str(k):v for k,v in pr.items()}})
  slices[g]=(test,snapshots)
 print('PREFLIGHT PASS: reproduced 240 prior structured predictions on all 120 identical test instances.')
 reference_hash=digest(dumps(ref))
 corpus_hash=digest(dumps([(str(f.relative_to(a.data)),hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(a.data.rglob('*.tbf'))]))
 dest=ROOT/'runs'/('high-budget-'+digest(dumps([reference_hash,corpus_hash]))[:12]);dest.mkdir(parents=True,exist_ok=True)
 save(dest/'offline_predictions.json',planned)
 save(dest/'manifest.json',{'corpus_hash':corpus_hash,'reference_hash':reference_hash,'counts':counts,'feedback_ids':{g:{k:[r['id'] for r in rs] for k,rs in ss.items()} for g,(tt,ss) in slices.items()}})
 report={}
 for k in (6,24,96,384):
  report['structured_'+str(k)]=metrics([lookup[r['id']] for r in planned],[r['predictions'][str(k)] for r in planned])
 for arm in ('qwen','episodic_6','episodic_24','hybrid_6','hybrid_24'):
  report[arm]=metrics([lookup[r['id']] for r in planned],[ref_by[r['id']][arm]['prediction'] for r in planned])
 save(dest/'offline_summary.json',report)
 print('OFFLINE', {k:round(v['accuracy']*100,2) for k,v in report.items()},flush=True)
 print('Results:',dest,flush=True)
 if a.mode=='offline':return
 if report['structured_384']['accuracy']<=report['structured_24']['accuracy']:
  print('STOP: higher budget did not improve on this subset; no further inference needed.',flush=True);return
 with urllib.request.urlopen('http://127.0.0.1:11434/api/tags',timeout=15) as r:tags=json.load(r)['models']
 model=next((m for m in tags if a.model in (m.get('name'),m.get('model'))),None)
 if model is None:raise SystemExit('Model not installed: '+a.model)
 live=dest/('live-'+digest(dumps([a.model,model.get('digest'),a.run_tag,(ROOT/'real_high_budget.py').read_text(),(ROOT/'corpus_v2.py').read_text(),(ROOT/'run.py').read_text()]))[:12]);live.mkdir(exist_ok=True)
 save(live/'manifest.json',{'model':a.model,'model_digest':model.get('digest'),'corpus_hash':corpus_hash,'reference_hash':reference_hash})
 api=Ollama('http://127.0.0.1:11434',a.model,live)
 schema={'type':'object','properties':{'label':{'type':'string','enum':list(LABELS)}},'required':['label'],'additionalProperties':False}
 rec=[]
 for j,r in enumerate(planned):
  rr=lookup[r['id']];u=public(rr);u['learned_prediction']=r['predictions']['384']
  # Same surrounding prompt as v2; only structured feedback budget changes.
  o,m=api.request('Classify the marked Mongolian constituent. SBJ subject, OBJ direct object, CMP complement, PRD predicate, ADV adverbial, ADJ attributive modifier. Return JSON label.',u,schema,64)
  v=o.get('label') if isinstance(o,dict) else None
  if v not in LABELS:v=None
  rec.append({'id':r['id'],'genre':r['genre'],'gold':r['gold'],'prediction':v,'structured_384':r['predictions']['384'],'metrics':m})
  save(live/'evaluation.json',rec)
  print(f'LIVE {j+1}/120 | hybrid_384={sum(x["prediction"]==x["gold"] for x in rec)}',flush=True)
 report['hybrid_384']=metrics([lookup[x['id']] for x in rec],[x['prediction'] for x in rec])
 paired={}
 for k in ('qwen','hybrid_24','structured_384'):
  pp=[x['prediction']==x['gold'] for x in rec];qq=[(x['structured_384'] if k=='structured_384' else ref_by[x['id']][k]['prediction'])==x['gold'] for x in rec]
  paired[k]={'repaired':sum(i>j for i,j in zip(pp,qq)),'regressed':sum(i<j for i,j in zip(pp,qq)),'delta_pp':100*(sum(pp)-sum(qq))/len(pp)}
 summary={'results':report,'hybrid_384_vs':paired,'actual_calls_this_run':api.actual,'cache_hits':api.cached}
 save(live/'summary.json',summary)
 print('FINAL', {k:round(v['accuracy']*100,2) for k,v in report.items()},flush=True);print('PAIRED',paired,flush=True);print('COMPLETE',live,flush=True)
if __name__=='__main__':main()
