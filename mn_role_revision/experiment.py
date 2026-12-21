"""Matched feedback diagnostic for role assignment, standard library only."""
import argparse,csv,json,random,urllib.request
from pathlib import Path
from benchmark import NAMES,OBJECTS,VERBS,public,target,score
from run import Ollama, predict, note, rule, save, dumps, digest, NOTE_SCHEMA, DESC
ROOT=Path(__file__).resolve().parent
PRIOR=json.loads((ROOT/'prior.json').read_text())
ORDERS=('SRO','RSO','OSR')
def make_data():
    old_sentences=set(OLD_SENTENCES)
    def block(group,idx,split):
        for nonce in range(1000):
            rng=random.Random(730301+group*1000+idx*37+nonce)
            persons=rng.sample(NAMES[group],2);obj,acc=rng.choice(OBJECTS[group])
            verb=VERBS[(group+idx)%4][(group+idx)%2]
            # Independent nuisance variables fixed within a block.
            suffix=' байж магадгүй' if (group+idx)%3==0 else ''
            rows=[]
            for swap in (0,1):
                s=persons[swap][0];r=persons[1-swap][1]
                for order in ORDERS:
                    words={'S':s,'R':r,'O':acc if order=='OSR' else obj}
                    seq=[words[k] for k in order]
                    seq[0]=seq[0][0].upper()+seq[0][1:]
                    sentence=' '.join(seq)+' '+verb+suffix+'.'
                    ids=['A','B','C']
                    gold={k:ids[order.index(v)] for k,v in [('agent','S'),('recipient','R'),('theme','O')]}
                    rows.append({'id':f'{split}-{group}-{idx}-{swap}-{order}','block':f'{split}-{group}-{idx}','swap':swap,'order':order,'sentence':sentence,'spans':dict(zip(ids,seq)),'gold':gold})
            if all(c['sentence'] not in old_sentences for c in rows):
                old_sentences.update(c['sentence'] for c in rows)
                return rows
        raise RuntimeError('Could not construct fresh block')
    return {s:[c for g,i in spec for c in block(g,i,s)] for s,spec in [('challenge',[(0,0),(1,0)]),('gate',[(2,0),(3,0)]),('test',[(g,i) for g in (4,5,6) for i in (0,1)])]}
def audit(d):
    allrows=sum(d.values(),[])
    assert len({r['sentence'] for r in allrows})==len(allrows)==60
    assert len({r['id'] for r in allrows})==60
    assert [len(d[k]) for k in ('challenge','gate','test')]==[12,12,36]
    for rr in d.values():
        for idx in range(0,len(rr),6):
            b=rr[idx:idx+6]
            assert len({r['block'] for r in b})==1
            assert {(r['swap'],r['order']) for r in b}=={(s,o) for s in (0,1) for o in ORDERS}
            for row in b:
                assert set(row['gold'].values())=={'A','B','C'}
                assert set(public(row))=={'sentence','candidate_spans'}
    print('PREFLIGHT PASS: 12 correction items, 12 gate items, 36 fresh held-out items; 10 contrastive blocks; no duplicate or prior benchmark sentences.',flush=True)
def compare(api,rows,n):
    return [{'id':c['id'],'block':c['block'],'order':c['order'],'swap':c['swap'],'input':public(c),'gold':c['gold'],'prediction':predict(api,c,'roles',rule(n))[0]} for c in rows]
def correct(rr):return sum(x['prediction']==x['gold'] for x in rr)
def aggregate(rr):
    blocks={}
    for r in rr:blocks.setdefault(r['block'],[]).append(r)
    return {'n':len(rr),'exact':correct(rr),'valid':sum(bool(r['prediction']) for r in rr),'complete_blocks':sum(correct(b)==len(b) for b in blocks.values()),'n_blocks':len(blocks),'by_order':{o:{'n':len(z),'exact':correct(z)} for o in ORDERS for z in [[r for r in rr if r['order']==o]]}}
def run(api,d,path):
    old=PRIOR['note']
    ch=compare(api,d['challenge'],old)
    feedback=[{'input':r['input'],'attempt':r['prediction'],'correction':r['gold']} for r in ch]
    full=PRIOR['source_feedback']+feedback
    # Same observed labeled examples, same initial note. Only revision instruction/organization differs.
    generic=note(api,'roles',full,old)
    grouped=[feedback[i:i+6] for i in range(0,len(feedback),6)]
    out,_=api.request('Revise the old semantic role procedure using corrected minimal contrasts. Each group contains the same two people and object in different word orders and with reversed roles. Compare the forms assigned each role, identify what changed and what stayed constant, and express an actionable rule grounded in observable surface features that works even when the order changes. Avoid repeating definitions or memorizing label IDs, names, or complete sentences. Write only an English procedure at most 100 words.',{'fields':{k:DESC[k] for k in ('agent','recipient','theme')},'source_feedback':PRIOR['source_feedback'],'contrast_groups':grouped,'previous_note':old},NOTE_SCHEMA,384)
    contrast=out.get('note','') if isinstance(out,dict) else ''
    contrast=contrast.strip() if isinstance(contrast,str) and 0<len(contrast.strip())<=1000 else ''
    candidates={'generic':generic,'contrastive':contrast}
    print(f'CHALLENGE old note: {correct(ch)}/{len(ch)}',flush=True)
    gates={'old':compare(api,d['gate'],old)}
    deployed={'old':old}
    for name,n in candidates.items():
        gates[name]=compare(api,d['gate'],n) if n else gates['old']
        accept=bool(n) and n!=old and correct(gates[name])>correct(gates['old'])
        deployed[name]=n if accept else old
        print(f'GATE {name}: {correct(gates["old"])}/12 -> {correct(gates[name])}/12 | accepted={accept}',flush=True)
    save(path/'revision.json',{'prior':PRIOR,'challenge':ch,'candidates':candidates,'gates':gates,'deployed':deployed})
    memories={'no_memory':'','old_note':old,'generic_revision':deployed['generic'],'contrastive_revision':deployed['contrastive']}
    diagnostic={name+'_candidate':n for name,n in candidates.items() if n and n!=deployed[name]}
    memories.update(diagnostic)
    results={name:[] for name in memories}
    for i,c in enumerate(d['test']):
        for name,n in memories.items():results[name].extend(compare(api,[c],n))
        save(path/'evaluation.json',results)
        print(f'TEST {i+1}/36: '+' | '.join(f'{name} {correct(r)}' for name,r in results.items()),flush=True)
    summary={'test':{k:aggregate(v) for k,v in results.items()},'gate':{k:aggregate(v) for k,v in gates.items()},'accepted':{k:deployed[k]!=old for k in candidates},'candidate_changed':{k:bool(v and v!=old) for k,v in candidates.items()},'actual_calls':api.actual,'cache_hits':api.cached}
    g=results['generic_revision'];h=results['contrastive_revision']
    summary['paired_contrastive_vs_generic']={'improved':sum(a['prediction']==a['gold'] and b['prediction']!=b['gold'] for a,b in zip(h,g)),'regressed':sum(b['prediction']==b['gold'] and a['prediction']!=a['gold'] for a,b in zip(h,g))}
    save(path/'summary.json',summary);print('FINAL',json.dumps(summary,ensure_ascii=False,indent=2))
    return summary
def main():
    p=argparse.ArgumentParser();p.add_argument('--model',default='qwen3:4b');p.add_argument('--ollama',default='http://127.0.0.1:11434');p.add_argument('--run-tag',default='default');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    d=make_data();audit(d)
    assert dumps(d)==dumps(json.loads((ROOT/'dataset.json').read_text()))
    if a.preflight_only:return
    with urllib.request.urlopen(a.ollama.rstrip('/')+'/api/tags',timeout=10) as resp:tags=json.load(resp)
    model=next((m for m in tags['models'] if m['name']==a.model),None)
    if model is None:raise SystemExit('Model missing: '+a.model)
    manifest={'model':a.model,'digest':model.get('digest'),'tag':a.run_tag,'url':a.ollama,'dataset':digest(dumps(d)),'prior':digest(dumps(PRIOR)),'code':digest(''.join((ROOT/f).read_text() for f in ['experiment.py','run.py','benchmark.py']))}
    path=ROOT/'runs'/digest(dumps(manifest))[:16];path.mkdir(parents=True,exist_ok=True);save(path/'manifest.json',manifest)
    print('Results:',path,flush=True);run(Ollama(a.ollama,a.model,path),d,path)
OLD_SENTENCES=set(json.loads((ROOT/'excluded.json').read_text()))
if __name__=='__main__':main()
