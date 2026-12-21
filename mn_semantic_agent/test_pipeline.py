"""Deterministic mock smoke test. Not a model experiment."""
import tempfile
from pathlib import Path
from benchmark import dataset, audit
from run import run, valid, workload
class Mock:
    actual=0
    cached=0
    def request(self,system,user,fmt,max_tokens):
        self.actual+=1
        assert set(user.get("input",{})) <= {"sentence","candidate_spans"}
        if "note" in fmt["properties"]:
            return {"note":"Mock procedure for code-path testing only."},{"prompt_tokens":0,"output_tokens":0,"seconds":0}
        gold=LOOKUP[user["input"]["sentence"]]["gold"]
        output={k:gold[k] for k in fmt["required"]}
        # Force challenge and gate errors before a revision, to exercise both paths.
        case=LOOKUP[user["input"]["sentence"]]
        if case["split"]=="challenge" or case["split"]=="gate":
            if "polarity" in output:output["polarity"]="negative" if output["polarity"]=="positive" else "positive"
        return output,{"prompt_tokens":0,"output_tokens":0,"seconds":0}
d=dataset();audit(d)
allrows=[c for m in (d["source"],d["retain"]) for v in m.values() for c in v]+sum([d[k] for k in ("challenge","gate","smoke","test")],[])
LOOKUP={c["sentence"]:c for c in allrows}
assert not valid({"agent":"A","recipient":"A","theme":"B"},"roles")
assert not valid({"polarity":"other"},"polarity")
assert len(workload(d,"pilot"))==12 and sum(c["verb_family"]<2 for c in workload(d,"pilot"))==6
with tempfile.TemporaryDirectory() as t:
    a=run(Mock(),d,Path(t),"pilot")
    assert a["initial_notes"]==3 and a["accepted_revisions"]==0
    assert all(v["exact"]==12 for v in a["groups"]["all"].values())
    assert all(v["n"]==12 for v in a["groups"]["all"].values())
    assert a["groups"]["all"]["staged_rules"]["logical_calls"]==36
    assert a["groups"]["all"]["joint_rules"]["logical_calls"]==12
    assert len(a["paired"])==4
print("MOCK PIPELINE PASS (not empirical evidence)")
