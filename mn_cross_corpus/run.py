"""Cross-resource feasibility screen. No LLM calls; frozen learned morphology skills."""
import argparse, collections as C, hashlib, json, re, random, sys, unicodedata, warnings
from pathlib import Path
import numpy as np
import sklearn
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier
from scipy.sparse import csr_matrix, hstack
from level4 import load, examples, matrix, labels, ids, score, pooled, GENRES, ROLES
from sklearn.exceptions import ConvergenceWarning
CASES=('NOM','GEN','DAT','ACC','ABL','INS','COM')
TASKS={'pos':('NN','NG','VS','JJ','NC','VDET3'),'phrase':('NP','VP','S','SBAR'),'role':ROLES}
ARMS=('raw','case','segment','both','shuffled_both')
BUDGETS=(24,96,384)
H=FeatureHasher(n_features=2**15,input_type='string',alternate_sign=True)
WORD=re.compile(r'[а-яёөү]+',re.I)
def norm(s): return unicodedata.normalize('NFC',s).casefold().strip()
def manifest(p):
    return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
def unique(rows):
    d=C.defaultdict(set)
    for w,y in rows:d[w].add(y)
    return [(w,next(iter(ys))) for w,ys in sorted(d.items()) if len(ys)==1],sum(len(ys)>1 for ys in d.values())
def read_uni(p):
    rows=[];n=0
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        cols=line.split('\t')
        if len(cols)!=3:continue
        lemma,w,tag=cols; w=norm(w); features=set(tag.split(';'));c=features&set(CASES)
        if WORD.fullmatch(w) and 'N' in features and len(c)==1:
            rows.append((w,next(iter(c))));n+=1
    q,bad=unique(rows)
    return q,dict(eligible_rows=n,ambiguous_words_removed=bad,counts=dict(C.Counter(y for _,y in q)))
def read_sig(p):
    rows=[];n=0
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        # Shared-task subtask 1: word<TAB>canonical morphs<TAB>formation code.
        cols=line.strip().split('\t')
        if len(cols)==3: w,morph,cat=cols
        else:
            m=re.fullmatch(r'(\S+)\s+(.+?)\s+([01]{3})',line.strip())
            if not m:continue
            w,morph,cat=m.groups()
        w=norm(w)
        if not WORD.fullmatch(w) or not re.fullmatch(r'[01]{3}',cat.strip()):continue
        if not morph.strip():continue
        # Canonical (not surface) morphology: count explicit @@-delimited morphs.
        # Avoid pretending canonical segments concatenate to the observed token.
        y='complex' if '@@' in morph else 'simple'
        rows.append((w,y));n+=1
    q,bad=unique(rows)
    return q,dict(eligible_rows=n,ambiguous_words_removed=bad,counts=dict(C.Counter(y for _,y in q)))
def find_sig(root):
    candidates=[]
    for p in root.rglob('*'):
        if not p.is_file() or p.stat().st_size>30_000_000:continue
        name=str(p.relative_to(root)).lower()
        if not re.search(r'(^|[^a-z])(mon|khk|mongolian)([^a-z]|$)',name) or 'train' not in name:continue
        if any(s in name for s in ('subtask2','subtask_2','sentence','baseline','prediction','submission','output')):continue
        try:q,_=read_sig(p)
        except (UnicodeDecodeError,OSError):continue
        if len(q)>=1000 and len(set(y for _,y in q))==2:candidates.append((p,len(q)))
    candidates=list({hashlib.sha256(p.read_bytes()).hexdigest():(p,n) for p,n in candidates}.values())
    if len(candidates)!=1:raise SystemExit('Expected exactly one Mongolian word-level training file. Candidates: '+str(candidates)+'; pass --sig-train explicitly.')
    return candidates[0][0]
def wordfeatures(w):
    return [f'len={min(len(w),16)}']+[f'{k}:suf={w[-k:]}' for k in range(1,5)]+[f'{k}:pre={w[:k]}' for k in range(1,5)]+[f'{k}:ng={w[i:i+k]}' for k in (2,3,4) for i in range(len(w)-k+1)]
def wm(words):return H.transform(wordfeatures(w) for w in words)
def fit(x,y,seed):
    # Same classifier for each arm; no model selection on test.
    return SGDClassifier(loss='log_loss',alpha=.001,max_iter=300,tol=1e-3,average=True,random_state=seed).fit(x,y)
def balanced(rows,classes,n,seed):
    out=[];rng=random.Random(seed)
    for c in classes:
        q=[r for r in rows if r[-1]==c];rng.shuffle(q)
        if len(q)<n:raise ValueError(f'class {c}: need {n}, available {len(q)}')
        out.extend(q[:n])
    return out
def source(rows,classes,held,perclass,seed):
    usable=[r for r in rows if r[0] not in held]
    q=balanced(usable,classes,perclass,seed)
    assert not set(w for w,_ in q)&held
    x=wm([w for w,_ in q]);y=[v for _,v in q];sh=y.copy();random.Random(seed+543).shuffle(sh)
    return fit(x,y,seed),fit(x,sh,seed),q,dict(C.Counter(v for _,v in usable))
def cache(model,roots):
    words=sorted({norm(w) for r in roots for w in r['w']});p=model.predict_proba(wm(words)).astype('float32')
    lookup=dict(zip(words,p))
    return {r['id']:np.array([lookup[norm(w)] for w in r['w']]) for r in roots}
def write(p,obj):
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(p)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--montree',type=Path,required=True);ap.add_argument('--unimorph',type=Path,required=True);ap.add_argument('--sig-root',type=Path);ap.add_argument('--sig-train',type=Path);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--profile',choices=['pilot','full'],default='pilot');ap.add_argument('--audit-only',action='store_true');a=ap.parse_args()
    u=a.unimorph/'khk' if a.unimorph.is_dir() else a.unimorph
    if not a.sig_train and not a.sig_root:ap.error('provide --sig-root or --sig-train')
    p=a.sig_train or find_sig(a.sig_root)
    uni,ua=read_uni(u);sig,sa=read_sig(p)
    roots,mt=load(a.montree);assert len(roots)==5778 and sum(len(r['role']) for r in roots)==32096,'Need original four MonTree v3 files'
    # Fix six case labels before inspecting target scores. NOM frequently absent from inflection tables.
    caseclasses=tuple(c for c in CASES if c!='NOM')
    segclasses=('simple','complex')
    # Equal 384 or 1536 source labels per skill, class balanced.
    sbudgets=(384,) if a.profile=='pilot' else (384,1536)
    seeds=(111,) if a.profile=='pilot' else (111,112,113)
    audit={'unimorph':{**manifest(u),**ua},'sigmorphon':{**manifest(p),**sa},'montree':mt,'source_word_overlap':len({w for w,_ in uni}&{w for w,_ in sig}),'source_classes':{'case':caseclasses,'segment':segclasses},'folds':{}}
    for g in GENRES:
        held={norm(w) for r in roots if r['genre']==g for w in r['w']}
        au=C.Counter(y for w,y in uni if w not in held);aseg=C.Counter(y for w,y in sig if w not in held)
        audit['folds'][g]={'held_types':len(held),'uni_overlap':sum(w in held for w,_ in uni),'sig_overlap':sum(w in held for w,_ in sig),'uni_remaining':dict(au),'sig_remaining':dict(aseg)}
        for c in caseclasses:assert au[c]>=max(sbudgets)//len(caseclasses),(g,c,au[c])
        for c in segclasses:assert aseg[c]>=max(sbudgets)//len(segclasses),(g,c,aseg[c])
    if a.out.exists():raise SystemExit('Output directory exists; use a new --out.')
    a.out.mkdir(parents=True);write(a.out/'audit.json',audit)
    print('DATA AUDIT PASS',ua,sa,flush=True)
    if a.audit_only:return
    out={'complete':False,'profile':a.profile,'versions':{'python':sys.version,'sklearn':sklearn.__version__,'numpy':np.__version__},'audit':audit,'source_budgets':sbudgets,'target_budgets':BUDGETS,'seeds':seeds,'folds':[]}
    for g in GENRES:
      testroots=[r for r in roots if r['genre']==g];pool=[r for r in roots if r['genre']!=g];held={norm(w) for r in testroots for w in r['w']}
      for seed in seeds:
       random.Random(seed).shuffle(pool)
       for sb in sbudgets:
        cm,cs,crows,_=source(uni,caseclasses,held,sb//6,seed);sm,ss,srows,_=source(sig,segclasses,held,sb//2,seed)
        cc,cc0,sc,sc0=[cache(m,roots) for m in (cm,cs,sm,ss)]
        fold={'genre':g,'seed':seed,'source_budget_per_skill':sb,'source_ids':{'case':[hashlib.sha256(w.encode()).hexdigest() for w,_ in crows],'segment':[hashlib.sha256(w.encode()).hexdigest() for w,_ in srows]},'tasks':{}}
        for t,classes in TASKS.items():
          tr=balanced(examples(pool,t),classes,384//len(classes),seed);te=balanced(examples(testroots,t),classes,30,943)
          rows=tr+te;n=len(tr);y=labels(rows);x=matrix(rows)
          c,c0,s,s0=[pooled(rows,cached) for cached in (cc,cc0,sc,sc0)]
          arms={'raw':x,'case':hstack([x,c],format='csr'),'segment':hstack([x,s],format='csr'),'both':hstack([x,c,s],format='csr'),'shuffled_both':hstack([x,c0,s0],format='csr')}
          task={'test_ids':ids(te),'gold':y[n:],'budgets':{}}
          for b in BUDGETS:
            idx=[i for i in range(n) if i%(384//len(classes))<b//len(classes)]
            assert len(idx)==b
            res={'train_ids':[ids(tr)[i] for i in idx],'arms':{}}
            for arm,z in arms.items():
                m=fit(z[idx],[y[i] for i in idx],seed);pred=m.predict(z[n:])
                res['arms'][arm]={**score(y[n:],pred),'predictions':pred.tolist()}
            task['budgets'][str(b)]=res
            print(g,seed,sb,t,b,' '.join(f'{k}={v["balanced"]*100:.2f}' for k,v in res['arms'].items()),flush=True)
          fold['tasks'][t]=task
        out['folds'].append(fold);write(a.out/'summary.json',out)
    out['complete']=True
    out['means']={str(sb):{str(b):{t:{arm:float(np.mean([f['tasks'][t]['budgets'][str(b)]['arms'][arm]['balanced'] for f in out['folds'] if f['source_budget_per_skill']==sb])) for arm in ARMS} for t in TASKS} for b in BUDGETS} for sb in sbudgets}
    write(a.out/'summary.json',out);print('COMPLETE',json.dumps(out['means']),flush=True)
if __name__=='__main__':main()
