"""Author-generated controlled Khalkha Mongolian sentence benchmark (not a corpus)."""
import random, json, csv
from pathlib import Path

FIELDS = {"roles":("agent","recipient","theme"), "polarity":("polarity",), "modality":("modality",)}
ALL = tuple(x for v in FIELDS.values() for x in v)
# Manually specified surface forms, not a general-purpose morphological generator.
NAMES = [
    [("Бат","Батад"),("Дорж","Доржид"),("Сараа","Сараад"),("Болд","Болдод")],
    [("Сүрэн","Сүрэнд"),("Энх","Энхэд"),("Туяа","Туяад"),("Оюун","Оюунд")],
    [("Мөнх","Мөнхөд"),("Баяр","Баярт"),("Билгүүн","Билгүүнд"),("Ану","Ануд")],
    [("Хулан","Хуланд"),("Тэмүүлэн","Тэмүүлэнд"),("Номин","Номинд"),("Сондор","Сондорт")],
    [("Цэцэг","Цэцэгт"),("Гэрэл","Гэрэлд"),("Алтан","Алтанд"),("Цолмон","Цолмонд")],
    [("Уянга","Уянгад"),("Баясгалан","Баясгаланд"),("Амар","Амарт"),("Эрдэнэ","Эрдэнэд")],
    [("Отгон","Отгонд"),("Солонго","Солонгод"),("Мишээл","Мишээлд"),("Төгөлдөр","Төгөлдөрт")],
]
OBJECTS = [
    [("ном","номыг"),("захидал","захидлыг"),("зураг","зургийг")],
    [("дэвтэр","дэвтрийг"),("бэлэг","бэлгийг"),("бичиг","бичгийг")],
    [("түлхүүр","түлхүүрийг"),("утас","утсыг"),("баримт","баримтыг")],
    [("сэтгүүл","сэтгүүлийг"),("карт","картыг"),("бичлэг","бичлэгийг")],
    [("газрын зураг","газрын зургийг"),("гэрэл зураг","гэрэл зургийг"),("мэндчилгээ","мэндчилгээг")],
    [("захиа","захиаг"),("гэрчилгээ","гэрчилгээг"),("тэмдэглэл","тэмдэглэлийг")],
    [("тайлан","тайланг"),("хүснэгт","хүснэгтийг"),("мэдээ","мэдээг")],
]
VERBS = [
    ("өгсөн","өгөөгүй"), ("явуулсан","явуулаагүй"),
    ("үзүүлсэн","үзүүлээгүй"), ("илгээсэн","илгээгээгүй"),
]
ORDERS = ("SRO","RSO","OSR")
CONDITIONS = ("affirmed","negated","possible_affirmed","possible_negated")

def make(group,serial,order,condition,verb,split):
    rng=random.Random(52371+group*1009+serial*17)
    (a,_),(_,r)=rng.sample(NAMES[group],2)
    o,acc=rng.choice(OBJECTS[group])
    parts={"S":a,"R":r,"O":acc if order.startswith("O") else o}
    forms=[parts[k] for k in order]
    forms[0]=forms[0][0].upper()+forms[0][1:]
    neg=condition in ("negated","possible_negated")
    poss=condition.startswith("possible")
    pred=VERBS[verb][int(neg)]+(" байж магадгүй" if poss else "")
    sentence=" ".join(forms)+" "+pred+"."
    ids=["A","B","C"] # in surface order; labels are span IDs, never semantic identities
    cand=dict(zip(ids,forms))
    gold={"agent":ids[order.index("S")],"recipient":ids[order.index("R")],"theme":ids[order.index("O")],
          "polarity":"negative" if neg else "positive","modality":"possible" if poss else "asserted"}
    return {"id":f"{split}-{group}-{serial}","split":split,"sentence":sentence,"spans":cand,"gold":gold,
            "order":order,"condition":condition,"verb_family":verb}

def dataset():
    # Acquisition: isolated skills; no object-first or negative+possible clauses.
    source={}
    source["roles"]=[make(0,i,("SRO","RSO")[i%2],"affirmed",i%2,"source-roles") for i in range(4)]
    source["polarity"]=[make(0,10+i,"SRO",("affirmed","negated")[i%2],(i//2)%2,"source-polarity") for i in range(4)]
    source["modality"]=[make(0,20+i,"SRO",("affirmed","possible_affirmed")[i%2],(i//2)%2,"source-modality") for i in range(4)]
    retain={k:[make(1,10*j+i,order,cond,i%2,"retain-"+k) for i,(order,cond) in enumerate(spec)]
            for j,(k,spec) in enumerate({
                "roles":[("SRO","affirmed"),("RSO","affirmed"),("RSO","affirmed")],
                "polarity":[("SRO","affirmed"),("SRO","negated"),("SRO","negated")],
                "modality":[("SRO","affirmed"),("SRO","possible_affirmed"),("SRO","possible_affirmed")]
            }.items())}
    # Challenge labels revealed to revision only, never from final test.
    challenge=[make(2,i,order,cond,i%2,"challenge") for i,(order,cond) in enumerate([
        ("OSR","affirmed"),("OSR","possible_negated"),("RSO","possible_negated"),("SRO","possible_affirmed")])]
    # Separate revision acceptance examples.
    gate=[make(3,i,order,cond,(i+1)%2,"gate") for i,(order,cond) in enumerate([
        ("OSR","negated"),("OSR","possible_negated"),("RSO","possible_negated"),("SRO","possible_affirmed")])]
    smoke=[make(4,i,order,cond,i%2,"smoke") for i,(order,cond) in enumerate([
        ("SRO","affirmed"),("RSO","negated"),("OSR","possible_affirmed"),("RSO","possible_negated")])]
    test=[]
    for h,g in enumerate((5,6)):
        for i,(order,cond) in enumerate((o,c) for o in ORDERS for c in CONDITIONS):
            # One block familiar predicates, one block held-out predicate families.
            test.append(make(g,i,order,cond,2*h+i%2,"test"))
    return dict(source=source,retain=retain,challenge=challenge,gate=gate,smoke=smoke,test=test)

def public(c): return {"sentence":c["sentence"],"candidate_spans":c["spans"]}
def target(c,skill): return {f:c["gold"][f] for f in (ALL if skill=="joint" else FIELDS[skill])}
def score(pred,c,skill):
    return int(isinstance(pred,dict) and all(pred.get(k)==v for k,v in target(c,skill).items()))

def audit(d):
    rows=[c for m in (d["source"],d["retain"]) for vv in m.values() for c in vv]+sum([d[k] for k in ("challenge","gate","smoke","test")],[])
    assert len({c["id"] for c in rows})==len(rows)
    assert len({c["sentence"] for c in rows})==len(rows), "duplicate sentence"
    for c in rows:
        assert set(c["gold"])==set(ALL)
        assert {c["gold"][k] for k in FIELDS["roles"]}=={"A","B","C"}
        assert all(v in c["sentence"] for v in c["spans"].values())
        assert set(public(c))=={"sentence","candidate_spans"}
        assert score(c["gold"],c,"joint")==1
    assert all(c["condition"]!="possible_negated" and c["order"]!="OSR" for v in d["source"].values() for c in v)
    assert len(d["test"])==24
    assert len({(c["order"],c["condition"]) for c in d["test"][:12]})==12
    print("PREFLIGHT PASS: unique split sentences; 12 source, 9 retention, 4 challenge, 4 revision-gate, 4 smoke, 24 held-out.",flush=True)

if __name__ == "__main__":
    d=dataset();audit(d)
    Path("dataset.json").write_text(json.dumps(d,ensure_ascii=False,indent=2))
    with open("dataset_review.csv","w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f);w.writerow(["split","id","sentence","agent","recipient","theme","polarity","modality"])
        rows=[c for m in (d["source"],d["retain"]) for vv in m.values() for c in vv]+sum([d[k] for k in ("challenge","gate","smoke","test")],[])
        for c in rows:w.writerow([c["split"],c["id"],c["sentence"],*[c["spans"][c["gold"][k]] for k in FIELDS["roles"]],c["gold"]["polarity"],c["gold"]["modality"]])
