"""Bounded self-improvement experiment; Python standard library."""
import argparse, hashlib, json, time, urllib.request
from pathlib import Path
from benchmark import dataset, audit, public, target, score, FIELDS, ALL

ROOT=Path(__file__).resolve().parent
def dumps(x): return json.dumps(x,ensure_ascii=False,sort_keys=True)
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8")
def digest(x): return hashlib.sha256(x.encode()).hexdigest()
DESC={"agent":"span ID of person performing the event","recipient":"span ID of person receiving the object or shown the object","theme":"span ID of object transferred or shown","polarity":"positive or negative event","modality":"asserted (speaker presents event as actual) or possible (speaker presents event as uncertain)"}
ENUM={k: ["A","B","C"] for k in FIELDS["roles"]}
ENUM.update(polarity=["positive","negative"],modality=["asserted","possible"])
def schema(keys):
    return {"type":"object","properties":{k:{"type":"string","enum":ENUM[k]} for k in keys},"required":list(keys),"additionalProperties":False}
NOTE_SCHEMA={"type":"object","properties":{"note":{"type":"string"}},"required":["note"],"additionalProperties":False}
def keys(skill): return ALL if skill=="joint" else FIELDS[skill]
def valid(out,skill):
    ks=keys(skill)
    if not isinstance(out,dict) or set(out)!=set(ks) or any(out[k] not in ENUM[k] for k in ks):return False
    return "agent" not in ks or len({out[k] for k in FIELDS["roles"]})==3

class Ollama:
    def __init__(self,url,model,path):
        self.url=url.rstrip("/");self.model=model;self.path=path
        self.cache={};self.actual=0;self.cached=0
        self.log=path/"calls.jsonl"
        if self.log.exists():
            for line in self.log.read_text().splitlines():
                try:
                    r=json.loads(line);self.cache[r["key"]]=r
                except (ValueError,KeyError): raise RuntimeError("Corrupt cache: use a new --run-tag rather than silently repairing it")
    def request(self,system,user,fmt,max_tokens):
        payload={"model":self.model,"messages":[{"role":"system","content":system},{"role":"user","content":dumps(user)}],"format":fmt,"stream":False,"think":False,"options":{"temperature":0,"seed":31,"num_ctx":8192,"num_predict":max_tokens}}
        key=digest(dumps(payload))
        if key in self.cache:
            self.cached+=1
            r=self.cache[key]
            return r["output"],r["metrics"]
        req=urllib.request.Request(self.url+"/api/chat",dumps(payload).encode(),{"Content-Type":"application/json"})
        start=time.monotonic()
        try:
            with urllib.request.urlopen(req,timeout=180) as response: raw=json.load(response)
        except Exception as e: raise RuntimeError(f"Ollama request failed: {e}; ensure model is installed and server is running. Re-run same command to resume.") from e
        content=raw.get("message",{}).get("content","")
        try: out=json.loads(content)
        except (ValueError,TypeError):out=None
        metrics={"seconds":time.monotonic()-start,"prompt_tokens":raw.get("prompt_eval_count"),"output_tokens":raw.get("eval_count")}
        r={"key":key,"request":payload,"output":out,"raw_content":content,"metrics":metrics}
        with self.log.open("a",encoding="utf-8") as f:f.write(dumps(r)+"\n")
        self.cache[key]=r;self.actual+=1
        return out,metrics

def predict(api,c,skill,memory=None):
    ks=keys(skill)
    system="Parse a Mongolian sentence into the requested semantic fields. Return only the structured JSON object. A/B/C refer to provided spans, not fixed semantic roles. Use learned notes or demonstrations if helpful. Do not invent a missing span."
    user={"fields":{k:DESC[k] for k in ks},"input":public(c)}
    if memory:user["memory"]=memory
    out,metrics=api.request(system,user,schema(ks),128)
    return (out if valid(out,skill) else {}),metrics

def note(api,skill,feedback,previous=""):
    system="Learn one reusable semantic-parsing procedure from corrected Mongolian examples. Infer patterns from evidence; avoid memorizing names, span IDs or complete examples. Write a compact English note, at most 100 words. If previous note is given, revise the procedure using the corrections. Do not claim rules unsupported by the examples."
    out,_=api.request(system,{"fields":{k:DESC[k] for k in keys(skill)},"feedback":feedback,"previous_note":previous},NOTE_SCHEMA,384)
    n=out.get("note","") if isinstance(out,dict) else ""
    return n.strip() if isinstance(n,str) and 0<len(n.strip())<=1000 else ""
def feedback(c,p,skill):return {"input":public(c),"attempt":p,"correction":target(c,skill)}
def demos(rows):return rows
def rule(n):return {"learned_procedure":n} if n else None
def check(api,rows,skill,n):
    preds=[predict(api,c,skill,rule(n))[0] for c in rows]
    return {"correct":sum(score(p,c,skill) for p,c in zip(preds,rows)),"n":len(rows),"records":[{"id":c["id"],"prediction":p,"gold":target(c,skill)} for p,c in zip(preds,rows)]}
def workload(d,profile):
    return d["test"] if profile=="full" else [d["test"][i+12*((i//4+i%4)%2)] for i in range(12)]
def run(api,d,path,profile):
    smoke=[predict(api,c,"joint")[0] for c in d["smoke"]]
    save(path/"smoke.json",[{"id":c["id"],"prediction":p,"gold":c["gold"]} for c,p in zip(d["smoke"],smoke)])
    print(f"LIVE PREFLIGHT: valid {sum(bool(p) for p in smoke)}/4, exact {sum(score(p,c,'joint') for p,c in zip(smoke,d['smoke']))}/4",flush=True)
    if sum(bool(p) for p in smoke)<3: raise RuntimeError("STOP: structured output failed; send smoke.json and terminal log")
    acquisition={};initial={};source={}
    for skill in FIELDS:
        source[skill]=[feedback(c,predict(api,c,skill)[0],skill) for c in d["source"][skill]]
        candidate=note(api,skill,source[skill])
        before=check(api,d["retain"][skill],skill,"")
        after=check(api,d["retain"][skill],skill,candidate) if candidate else before
        accepted=bool(candidate) and after["correct"]>=max(1,before["correct"])
        initial[skill]=candidate if accepted else ""
        acquisition[skill]={"feedback":source[skill],"candidate":candidate,"baseline":before,"candidate_retention":after,"accepted":accepted,"note":initial[skill]}
        save(path/"acquisition.json",acquisition)
        print(f"ACQUIRE {skill}: {before['correct']}/3 -> {after['correct']}/3 | {'retain' if accepted else 'reject'}",flush=True)
    revision={};revised=dict(initial);challenges={}
    for skill in FIELDS:
        challenges[skill]=[feedback(c,predict(api,c,skill,rule(initial[skill]))[0],skill) for c in d["challenge"]]
        old=check(api,d["gate"],skill,initial[skill])
        prior=check(api,d["retain"][skill],skill,initial[skill])
        has_error=any(r["attempt"]!=r["correction"] for r in challenges[skill])
        candidate=note(api,skill,source[skill]+challenges[skill],initial[skill]) if has_error else ""
        new=check(api,d["gate"],skill,candidate) if candidate else old
        retention=check(api,d["retain"][skill],skill,candidate) if candidate else prior
        accepted=bool(candidate) and new["correct"]>old["correct"] and retention["correct"]>=prior["correct"]
        if accepted: revised[skill]=candidate
        revision[skill]={"feedback":challenges[skill],"candidate":candidate,"prior_gate":old,"candidate_gate":new,"prior_retention":prior,"candidate_retention":retention,"accepted":accepted,"note":revised[skill],"challenge_error":has_error}
        save(path/"revision.json",revision)
        print(f"REVISE {skill}: gate {old['correct']}/4 -> {new['correct']}/4 | retention {prior['correct']}/3 -> {retention['correct']}/3 | {'accept' if accepted else 'keep'}",flush=True)
    graph={"nodes":{k:{"initial":initial[k],"revised":revised[k],"version":int(bool(initial[k]))+int(revision[k]["accepted"]),"source_ids":[c["id"] for c in d["source"][k]],"challenge_ids":[c["id"] for c in d["challenge"]] if revision[k]["accepted"] else []} for k in FIELDS},"edges":[[k,"semantic_frame"] for k in FIELDS],"topology":"predefined; only note content is learned"}
    save(path/"skill_graph.json",graph)
    print("MEMORY FROZEN. Held-out evaluation.",flush=True)
    arms=["joint_no_memory","joint_episodic","joint_rules","staged_no_memory","staged_rules","staged_revised","staged_episodic_updated"]
    rows=[]
    for i,c in enumerate(workload(d,profile)):
        rec={"id":c["id"],"sentence":c["sentence"],"gold":c["gold"],"order":c["order"],"condition":c["condition"],"familiar_predicate":c["verb_family"]<2,"arms":{}}
        for arm in arms:
            calls=[]
            if arm.startswith("joint"):
                mem=None
                if arm=="joint_episodic":mem={k:demos(source[k]) for k in FIELDS}
                if arm=="joint_rules":mem={k:v for k,v in initial.items() if v}
                pred,m=predict(api,c,"joint",mem);calls.append(m);ok=bool(pred)
            else:
                pred={};ok=True
                for skill in FIELDS:
                    mem=None
                    if arm=="staged_rules":mem=rule(initial[skill])
                    if arm=="staged_revised":mem=rule(revised[skill])
                    if arm=="staged_episodic_updated":mem={"demonstrations":demos(source[skill]+challenges[skill])}
                    p,m=predict(api,c,skill,mem);pred.update(p);calls.append(m);ok=ok and bool(p)
            rec["arms"][arm]={"prediction":pred,"valid":ok,"exact":score(pred,c,"joint"),"field_correct":{k:int(pred.get(k)==c["gold"][k]) for k in ALL},"calls":calls}
        rows.append(rec);save(path/"evaluation.json",rows)
        print(f"EVAL {i+1}/{len(workload(d,profile))}: "+" ".join(f"{a}={sum(r['arms'][a]['exact'] for r in rows)}" for a in arms),flush=True)
    def aggregate(rr,a):
        ar=[r["arms"][a] for r in rr]
        return {"n":len(ar),"exact":sum(x["exact"] for x in ar),"valid":sum(x["valid"] for x in ar),"roles_exact":sum(all(x["field_correct"][k] for k in FIELDS["roles"]) for x in ar),"polarity_correct":sum(x["field_correct"]["polarity"] for x in ar),"modality_correct":sum(x["field_correct"]["modality"] for x in ar),"logical_calls":sum(len(x["calls"]) for x in ar),"prompt_tokens_sum":sum(m["prompt_tokens"] or 0 for x in ar for m in x["calls"]),"output_tokens_sum":sum(m["output_tokens"] or 0 for x in ar for m in x["calls"])}
    groups={"all":rows,"object_first":[r for r in rows if r["order"]=="OSR"],"negative_possible":[r for r in rows if r["condition"]=="possible_negated"],"familiar":[r for r in rows if r["familiar_predicate"]],"unfamiliar":[r for r in rows if not r["familiar_predicate"]]}
    summary={"profile":profile,"groups":{g:{a:aggregate(rr,a) for a in arms} for g,rr in groups.items()},"initial_notes":sum(bool(n) for n in initial.values()),"accepted_revisions":sum(x["accepted"] for x in revision.values()),"actual_calls_this_run":api.actual,"cache_hits_this_run":api.cached}
    summary["paired"]={}
    for a,b in [("joint_rules","joint_no_memory"),("staged_rules","staged_no_memory"),("staged_revised","staged_rules"),("staged_revised","staged_episodic_updated")]:
        aa=[r["arms"][a]["exact"] for r in rows];bb=[r["arms"][b]["exact"] for r in rows]
        summary["paired"][a+"_vs_"+b]={"improved":sum(x>y for x,y in zip(aa,bb)),"regressed":sum(x<y for x,y in zip(aa,bb)),"delta_pp":100*(sum(aa)-sum(bb))/len(rows)}
    save(path/"summary.json",summary)
    print("\nFINAL (exact frame / roles / polarity / modality):")
    for a,v in summary["groups"]["all"].items():print(f"{a:27s} {v['exact']:2}/{v['n']} | {v['roles_exact']:2}/{v['n']} | {v['polarity_correct']:2}/{v['n']} | {v['modality_correct']:2}/{v['n']}")
    print("Paired comparisons:",dumps(summary["paired"]))
    print(f"COMPLETE. {path}/summary.json | actual calls {api.actual}, cache hits {api.cached}",flush=True)
    return summary
def main():
    p=argparse.ArgumentParser();p.add_argument("--model",default="qwen3:4b");p.add_argument("--profile",choices=["pilot","full"],default="pilot");p.add_argument("--ollama",default="http://127.0.0.1:11434");p.add_argument("--run-tag",default="default");p.add_argument("--preflight-only",action="store_true")
    a=p.parse_args();d=dataset();audit(d)
    assert dumps(d)==dumps(json.loads((ROOT/"dataset.json").read_text()))
    if a.preflight_only:return
    try:
        with urllib.request.urlopen(a.ollama.rstrip("/")+"/api/tags",timeout=10) as response: tags=json.load(response)
    except Exception as e: raise SystemExit(f"Ollama unavailable: {e}. Start Ollama first.")
    models=[m for m in tags.get("models",[]) if m.get("name")==a.model or m.get("model")==a.model]
    if not models:raise SystemExit(f"Model {a.model} not found; run ollama pull {a.model}")
    manifest={"model":a.model,"model_digest":models[0].get("digest"),"profile":a.profile,"url":a.ollama,"tag":a.run_tag,"dataset_hash":digest(dumps(d)),"code_hash":digest((ROOT/"run.py").read_text()+(ROOT/"benchmark.py").read_text())}
    path=ROOT/"runs"/digest(dumps(manifest))[:16];path.mkdir(parents=True,exist_ok=True);save(path/"manifest.json",manifest)
    print("Results:",path,flush=True)
    run(Ollama(a.ollama,a.model,path),d,path,a.profile)
if __name__=="__main__":main()
