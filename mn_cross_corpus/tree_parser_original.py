import re
GENRES=("literary","newspaper","official","scientific")
def norm(s):return ' '.join(s.casefold().split())
def tagparts(tag):return set(tag.upper().split('-'))
def role(tag):
    z=[v for k,v in LABELS.items() if k in tagparts(tag)]
    return z[0] if len(z)==1 else None
def parse_ptb(raw):
    # Penn Treebank notation, including unlabeled outer parentheses.
    raw='\n'.join(x for x in raw.splitlines() if not x.lstrip().startswith(('#',';;')))
    tokens=re.findall(r'\(|\)|[^\s()]+',raw)
    i=0
    def node():
        nonlocal i
        if tokens[i]!='(':raise ValueError(f'Expected open bracket at token {i}')
        i+=1
        if i>=len(tokens):raise ValueError('Unclosed tree')
        label=''
        if tokens[i] not in ('(',')'):label=tokens[i];i+=1
        children=[]
        while i<len(tokens) and tokens[i]!=')':
            if tokens[i]=='(':children.append(node())
            else:children.append(tokens[i]);i+=1
        if i>=len(tokens):raise ValueError('Unclosed tree')
        i+=1
        return (label,children)
    out=[]
    while i<len(tokens):
        if tokens[i]!='(':raise ValueError(f'Unexpected top-level token {tokens[i]!r} at token {i}; send parser error and first 20 lines of file')
        out.append(node())
    return out
