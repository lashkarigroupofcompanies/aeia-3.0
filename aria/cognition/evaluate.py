"""Held-out reasoning evaluation that never writes knowledge to the database."""
import json,math,collections
from .query import Engine
from .graph import normalize

ABSTAIN={"unknown","ambiguous","conflict","budget","limit","insufficient"}
def comparable(value):
 if isinstance(value,bool):return "yes" if value else "no"
 if value is None:return ""
 text=str(value).strip()
 return " ".join(text.casefold().split()).strip(" .!?")

def evaluate(db,records,scope="global",*,include_items=False,limit=100000):
 """Exact answer/specified abstention and basic reliability diagnostics.
 This is a measurement, NOT a confidence calibration/training procedure.
 """
 if not 1<=limit<=1000000:raise ValueError("Invalid evaluation size")
 e=Engine(db);groups=collections.defaultdict(lambda:collections.Counter())
 totals=collections.Counter();details=[];brier=[];bins=[[] for _ in range(10)]
 for i,row in enumerate(records):
  if i>=limit:raise ValueError("Evaluation record limit exceeded")
  if not isinstance(row,dict) or set(row)-{"query","expected","expected_stop","category","scope","id"} or "query" not in row or not ({"expected","expected_stop"}&set(row)):raise ValueError("Invalid held-out test record")
  test_scope=row.get("scope",scope);query=row["query"];z=e.ask(query,test_scope,legacy=False)
  answer=z.get("answer","");stop=z.get("stop","unknown")
  expected=row.get("expected");expected_stop=row.get("expected_stop")
  is_unknown=expected_stop in ABSTAIN and expected in (None,"")
  emitted=bool(answer) and stop=="supported"
  if isinstance(expected,list):
   labels=z.get("labels")
   if not isinstance(labels,list):labels=[x.strip() for x in answer.split(";")] if answer else []
   exact=sorted(set(map(comparable,labels)))==sorted(set(map(comparable,expected))) and emitted
  else:exact=emitted and comparable(answer)==comparable(expected)
  if is_unknown:exact=stop==expected_stop and not emitted
  elif expected_stop is not None:exact=exact and stop==expected_stop
  ok=bool(exact);cat=str(row.get("category","general"));g=groups[cat]
  for c in (totals,g):
   c["total"]+=1;c["correct"]+=int(ok);c["answers_emitted"]+=int(emitted)
   c["correct_emitted"]+=int(ok and emitted);c["unknown_cases"]+=int(is_unknown)
   c["unknown_emitted"]+=int(is_unknown and emitted);c["abstentions"]+=int(not emitted)
  confidence=z.get("confidence")
  if emitted and type(confidence) in (int,float) and math.isfinite(confidence) and 0<=confidence<=1:
   brier.append((confidence-float(ok))**2);bins[min(9,int(confidence*10))].append((confidence,float(ok)))
  if include_items:details.append({"id":row.get("id",i),"category":cat,"expected":expected,"expected_stop":expected_stop,"actual":answer,"stop":stop,"correct":ok,"method":z.get("method"),"confidence":confidence})
 def summary(c):
  d=dict(c);n=c["total"];em=c["answers_emitted"];unknown=c["unknown_cases"]
  d.update(accuracy=c["correct"]/n if n else None,coverage=em/n if n else None,selective_accuracy=c["correct_emitted"]/em if em else None,unknown_false_answer_rate=c["unknown_emitted"]/unknown if unknown else None)
  return d
 result={"overall":summary(totals),"groups":{k:summary(v) for k,v in sorted(groups.items())},"heuristic_confidence_brier_emitted":sum(brier)/len(brier) if brier else None,"heuristic_confidence_ece_emitted":sum(len(x)*abs(sum(a for a,b in x)/len(x)-sum(b for a,b in x)/len(x)) for x in bins if x)/len(brier) if brier else None,"confidence_note":"Reliability diagnostics on emitted answers; heuristic scores are not calibrated probabilities."}
 if include_items:result["items"]=details
 return result
