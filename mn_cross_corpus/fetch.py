"""Fetch only relevant public files from official repositories, pinned by commit."""
import json, urllib.request, urllib.parse, re
from pathlib import Path
from run import read_sig
ROOT=Path('data')
def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'mn-cross-corpus-research'})
    with urllib.request.urlopen(req,timeout=90) as f:return f.read()
def commit(repo):
    return json.loads(get(f'https://api.github.com/repos/{repo}/commits/main'))['sha']
def download(repo,sha,path,dest):
    url=f'https://raw.githubusercontent.com/{repo}/{sha}/'+urllib.parse.quote(path)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(get(url))
    print('FETCHED',dest,flush=True)
def main():
    u='unimorph/khk';s='sigmorphon/2022SegmentationST'
    us="c062afd9bf2dc36f54cc8f16efecfd97fc4a6b8c";ss="ac161e1107e423577e922b05f8c43c6ebad6722a"
    download(u,us,'khk',ROOT/'unimorph'/'khk')
    tree=json.loads(get(f'https://api.github.com/repos/{s}/git/trees/{ss}?recursive=1'))
    if tree.get('truncated'):raise SystemExit('GitHub tree truncated; use manual clone per README')
    candidates=[]
    for item in tree['tree']:
        path=item['path'];n=path.lower()
        if item['type']!='blob' or not n.startswith('data/') or item.get('size',0)>30_000_000:continue
        if not re.search(r'(^|[^a-z])(mon|khk|mongolian)([^a-z]|$)',n) or 'train' not in n:continue
        if any(x in n for x in ('sentence','subtask2','subtask_2')):continue
        dest=ROOT/'sigmorphon'/path
        download(s,ss,path,dest)
        try:r,_=read_sig(dest)
        except UnicodeDecodeError:continue
        if len(r)>=1000:candidates.append(str(dest))
    (ROOT/'provenance.json').write_text(json.dumps({'unimorph':{'repo':u,'commit':us},'sigmorphon':{'repo':s,'commit':ss,'eligible_candidates':candidates}},indent=2))
    if not candidates:raise SystemExit('No eligible word training file found; inspect repository manually')
    print('SOURCE DOWNLOAD COMPLETE',candidates,flush=True)
if __name__=='__main__':main()
