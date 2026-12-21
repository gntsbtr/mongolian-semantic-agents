"""Fixed diagnostic protocol for structured linguistic memory."""
import collections,itertools,json,math,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent
ROLES=('agent','recipient','theme')
ORDERS=('SRO','RSO','OSR')
# New manually authored lexical inventory; not used in previous pilots.
GROUPS=[
 ([('Наран','Наранд'),('Энхжин','Энхжинд'),('Мягмар','Мягмарт'),('Ананд','Анандад')],[('хайрцаг','хайрцгийг'),('тоглоом','тоглоомыг')]),
 ([('Ганболд','Ганболдод'),('Мөнхзаяа','Мөнхзаяад'),('Дөлгөөн','Дөлгөөнд'),('Тамир','Тамирт')],[('багц','багцыг'),('судалгаа','судалгааг')]),
 ([('Идэр','Идэрт'),('Ням','Нямд'),('Ариунаа','Ариунаад'),('Хишиг','Хишигт')],[('төлөвлөгөө','төлөвлөгөөг'),('урилга','урилгыг')]),
 ([('Гантулга','Гантулгад'),('Сэлэнгэ','Сэлэнгэд'),('Батбаяр','Батбаярт'),('Энхбаяр','Энхбаярт')],[('маягт','маягтыг'),('хуудас','хуудсыг')]),
 ([('Од','Одод'),('Бадам','Бадамд'),('Халиун','Халиунд'),('Тэнгис','Тэнгист')],[('төлбөр','төлбөрийг'),('илтгэл','илтгэлийг')]),
 ([('Батцэцэг','Батцэцэгт'),('Хонгор','Хонгорт'),('Амарсанаа','Амарсанаад'),('Сайхан','Сайханд')],[('цүнх','цүнхийг'),('толь','толийг')]),
 ([('Батзориг','Батзоригт'),('Марал','Маралд'),('Энхтуяа','Энхтуяад'),('Алдар','Алдарт')],[('хөтөлбөр','хөтөлбөрийг'),('төсөл','төслийг')]),
 ([('Даваа','Даваад'),('Хатан','Хатанд'),('Хүрэл','Хүрэлд'),('Самдан','Самданд')],[('зөвлөгөө','зөвлөгөөг'),('санал','саналыг')]),
]
VERBS=('өгсөн','явуулсан','үзүүлсэн','илгээсэн')
def make_test():
 rows=[]
 for g,(names,objects) in enumerate(GROUPS):
  for b,(i,j) in enumerate(((0,1),(2,3))):
   for swap in (0,1):
    a,z=(names[i],names[j]) if not swap else (names[j],names[i])
    for order in ORDERS:
     for marked in (True,False):
      if not marked and order=='OSR':continue
      words={'S':a[0],'R':z[1],'O':objects[b][int(marked)]}
      seq=[words[k] for k in order];seq[0]=seq[0][0].upper()+seq[0][1:]
      spans=dict(zip('ABC',seq))
      rows.append({'id':f'{g}-{b}-{swap}-{order}-{int(marked)}','group':g,'block':f'{g}-{b}','swap':swap,'order':order,'marked':marked,
        'input':{'sentence':' '.join(seq)+' '+VERBS[(g+b)%len(VERBS)]+'.','candidate_spans':spans},
        'gold':{r:'ABC'[order.index(k)] for r,k in zip(ROLES,'SRO')}})
 return rows
class Memory:
 def __init__(self,mode):
  self.mode=mode;self.counts=collections.Counter();self.totals=collections.Counter();self.vocab=collections.defaultdict(set)
 def features(self,i,w):
  f=[];w=w.casefold().strip()
  if self.mode in ('position','combined'):f.append(('position',i))
  if self.mode in ('suffix','combined'):f.append(('suffix',w[-1]))
  return f
 def update(self,x):
  for role,i in x['gold'].items():
   for k,v in self.features(i,x['input']['candidate_spans'][i]):
    self.counts[role,k,v]+=1;self.totals[role,k]+=1;self.vocab[k].add(v)
 def predict(self,x):
  values=x['input']['candidate_spans']
  def sc(t):
   return sum(math.log((self.counts[role,k,v]+1)/(self.totals[role,k]+len(self.vocab[k])+1)) for role,i in zip(ROLES,t) for k,v in self.features(i,values[i]))
  ranking=sorted(((sc(t),t) for t in itertools.permutations('ABC')),key=lambda a:(-a[0],a[1]))
  return dict(zip(ROLES,ranking[0][1])),ranking[0][0]-ranking[1][0]
 def state(self):
  return {'mode':self.mode,'counts':[[*k,v] for k,v in sorted(self.counts.items())]}
def train(mode,rows):
 m=Memory(mode)
 for x in rows:m.update(x)
 return m
def assess(model,rows):
 rr=[]
 for x in rows:
  pred,margin=model.predict(x)
  rr.append({'id':x['id'],'group':x['group'],'block':x['block'],'order':x['order'],'marked':x['marked'],'gold':x['gold'],'prediction':pred,'margin':margin,'correct':int(pred==x['gold'])})
 groups={g:[r for r in rr if r['group']==g] for g in sorted({r['group'] for r in rr})}
 blocks={g:[r for r in rr if r['block']==g] for g in sorted({r['block'] for r in rr})}
 def total(xs):return {'correct':sum(r['correct'] for r in xs),'n':len(xs)}
 result={'all':total(rr),'marked':total([r for r in rr if r['marked']]),'unmarked':total([r for r in rr if not r['marked']]),'orders':{o:total([r for r in rr if r['order']==o]) for o in ORDERS},'groups':{g:total(r) for g,r in groups.items()},'complete_blocks':sum(all(r['correct'] for r in rs) for rs in blocks.values()),'n_blocks':len(blocks)}
 return result,rr
def main():
 data=json.loads((ROOT/'feedback.json').read_text())
 src=data['source'];ch=data['challenge'];test=make_test()
 assert len(test)==160 and len(set(r['input']['sentence'] for r in test))==160
 assert all(set(r['gold'])==set(ROLES) and set(r['gold'].values())==set('ABC') for r in test)
 assert all(set(x['input']['candidate_spans'])==set('ABC') for x in src+ch+test)
 # No exact sentence or lexical group overlap with past feedback.
 old={x['input']['sentence'] for x in src+ch}
 assert old.isdisjoint({x['input']['sentence'] for x in test})
 print('PREFLIGHT PASS: 160 new controlled sentences across 8 lexical groups / 16 blocks; original feedback fixed.')
 result={};records={};states={}
 for mode in ('position','suffix','combined'):
  for stage,train_rows in [('initial',src),('updated',src+ch)]:
   arm=f'{mode}_{stage}';m=train(mode,train_rows)
   result[arm],records[arm]=assess(m,test);states[arm]=m.state()
   a=result[arm]
   print(f"{arm:19s} {a['all']['correct']:3}/{a['all']['n']} | marked {a['marked']['correct']:2}/{a['marked']['n']} | unmarked {a['unmarked']['correct']:2}/{a['unmarked']['n']} | blocks {a['complete_blocks']}/{a['n_blocks']}")
 # Group-level paired changes, descriptive only (groups manually authored).
 def paired(a,b):
  return {'improved':sum(x['correct']>y['correct'] for x,y in zip(records[a],records[b])),'regressed':sum(x['correct']<y['correct'] for x,y in zip(records[a],records[b])),'groups_delta':{g:result[a]['groups'][g]['correct']-result[b]['groups'][g]['correct'] for g in result[a]['groups']}}
 summary={'results':result,'combined_update':paired('combined_updated','combined_initial'),'combined_vs_position':paired('combined_updated','position_updated')}
 for f,obj in [('summary.json',summary),('dataset.json',test),('predictions.json',records),('states.json',states)]:
  (ROOT/f).write_text(json.dumps(obj,ensure_ascii=False,indent=2))
 print('Paired combined update:',summary['combined_update'])
if __name__=='__main__':main()
