"""Explicit semantic graph, provenance-aware resolution, stable IDs and learning."""
import math,re,time,unicodedata,json
from collections import defaultdict
from decimal import Decimal,InvalidOperation
from .schema import require_tx,bump,js,metric
MAX_TEXT=4096
def normalize(x):
 if not isinstance(x,str):raise ValueError("Expected text entity")
 x=" ".join(unicodedata.normalize("NFKC",x).casefold().split())
 if not x or len(x)>MAX_TEXT:raise ValueError("Empty or oversized entity")
 return x
def name(x):return normalize(x).replace(" ","_")
def finite(x):
 if isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) or not 0<=x<=1:raise ValueError("Expected confidence in [0,1]")
 return float(x)
def typed(x,kind=None):
 if isinstance(x,bool):kind="boolean";x=str(x).lower()
 if isinstance(x,(int,float,Decimal)) and not isinstance(x,bool):kind="number";x=str(x)
 x=str(x);kind=kind or "entity"
 if kind not in {"entity","concept","event","text","number","boolean"}:raise ValueError("Invalid node type")
 if kind=="number":
  try:
   d=Decimal(x)
   if not d.is_finite() or abs(d.adjusted())>30 or len(d.as_tuple().digits)>128:raise ValueError("Number out of bounds")
   x=format(d.normalize(),"f")
  except (InvalidOperation,ValueError) as ex:raise ValueError("Invalid numerical value") from ex
 if kind=="boolean" and normalize(x) not in {"true","false"}:raise ValueError("Invalid boolean")
 return kind,normalize(x),x.strip()
def timestamp(x):
 if x is None:return None
 if type(x) is not int or not 0<=x<2**63:raise ValueError("Invalid time/version")
 return x
# Defaults specify only declared semantic cardinality, never answers or inferred rules.
KNOWN={"capital":"one","born_in":"many","lives_in":"one","located_in":"many","colour":"many","holds":"many","opens":"many","works_at":"many","speaks":"many","owns":"many","borrows":"many","manager":"many","mentor":"many","coach":"many","stores":"many","has_pet":"many"}
class Graph:
 def __init__(self,db):self.db=db
 def register(self,value,kind=None):
  require_tx(self.db)
  k,key,label=typed(value,kind)
  self.db.execute("INSERT OR IGNORE INTO r6_nodes(kind,key,label) VALUES(?,?,?)",(k,key,label))
  return self.db.execute("SELECT id FROM r6_nodes WHERE kind=? AND key=?",(k,key)).fetchone()[0]
 def locate(self,value,scope="global",kind=None):
  k,key,_=typed(value,kind)
  if k=="entity":
   aliases=self.db.execute("SELECT DISTINCT node FROM r6_aliases WHERE scope=? AND alias=?",(scope,key)).fetchall()
   if len(aliases)>1:return None
   if aliases:return aliases[0][0]
  row=self.db.execute("SELECT id FROM r6_nodes WHERE kind=? AND key=?",(k,key)).fetchone()
  if row:return row[0]
  # Typed concepts/events are queryable without inventing entities.
  if kind is None and isinstance(value,str):
   alternatives=self.db.execute("SELECT id FROM r6_nodes WHERE key=? LIMIT 2",(key,)).fetchall()
   if len(alternatives)==1:return alternatives[0][0]
  return None
 def entity(self,id):
  return self.db.execute("SELECT key,label,kind FROM r6_nodes WHERE id=?",(id,)).fetchone()
 def alias(self,alias,target,source,scope="global"):
  require_tx(self.db);scope=normalize(scope);key=normalize(alias)
  id=self.locate(target,scope)
  if id is None:
   if self.db.execute("SELECT 1 FROM r6_aliases WHERE scope=? AND alias=?",(scope,normalize(target))).fetchone():raise ValueError("Alias target is ambiguous")
   id=self.register(target)
  if key==self.entity(id)[0]:return
  self.db.execute("INSERT OR IGNORE INTO r6_aliases VALUES(?,?,?,?)",(scope,key,id,normalize(source)));bump(self.db)
 def predicate(self,rel,cardinality=None,domain=None,range_type=None):
  require_tx(self.db);key=name(rel)
  if cardinality is not None and cardinality not in {"one","many"}:raise ValueError("Invalid cardinality")
  self.db.execute("INSERT OR IGNORE INTO r6_predicates(key,label,cardinality,domain,range_type) VALUES(?,?,?,?,?)",(key,str(rel),cardinality or KNOWN.get(key,"many"),domain,range_type))
  row=self.db.execute("SELECT id,cardinality,domain,range_type FROM r6_predicates WHERE key=?",(key,)).fetchone()
  if cardinality and cardinality!=row[1]:raise ValueError("Predicate cardinality change requires explicit migration")
  if (domain is not None and row[2]!=domain) or (range_type is not None and row[3]!=range_type):raise ValueError("Predicate type change requires explicit migration")
  return row[0]
 def pred_id(self,rel):
  row=self.db.execute("SELECT id FROM r6_predicates WHERE key=?",(name(rel),)).fetchone()
  return row[0] if row else None
 def add(self,subject,relation,value,*,scope="global",stream,byte,ordinal=0,source=None,trust=.9,weight=.8,status="verified",negative=False,version=None,valid_from=None,valid_to=None,qualifiers=None,subject_kind=None,value_kind=None,cardinality=None,excerpt=""):
  require_tx(self.db)
  scope=normalize(scope);stream=str(stream);source=normalize(source or stream);trust=finite(trust);weight=finite(weight)
  if type(byte) is not int or byte<0 or type(ordinal) is not int or ordinal<0:raise ValueError("Invalid record position")
  if type(negative) is not bool:raise ValueError("Invalid polarity")
  if status not in {"verified","observed","legacy","hypothesis"}:raise ValueError("Invalid status")
  if qualifiers is not None and not isinstance(qualifiers,dict):raise ValueError("Qualifiers must be object")
  version,valid_from,valid_to=map(timestamp,(version,valid_from,valid_to))
  if valid_from is not None and valid_to is not None and valid_to<=valid_from:raise ValueError("Invalid interval")
  def node(value,kind):
   found=self.locate(value,scope,kind)
   if found is not None:return found
   if isinstance(value,str) and kind in (None,"entity"):
    aliases=self.db.execute("SELECT DISTINCT node FROM r6_aliases WHERE scope=? AND alias=?",(scope,normalize(value))).fetchall()
    if len(aliases)>1:raise ValueError("Ambiguous alias; provide an unambiguous entity")
   return self.register(value,kind)
  s=node(subject,subject_kind);p=self.predicate(relation,cardinality);o=node(value,value_kind)
  domain,range_type=self.db.execute("SELECT domain,range_type FROM r6_predicates WHERE id=?",(p,)).fetchone()
  if domain is not None and self.entity(s)[2]!=domain:raise ValueError("Subject does not match relation domain")
  if range_type is not None and self.entity(o)[2]!=range_type:raise ValueError("Value does not match relation range")
  row=(scope,s,p,o,int(negative),trust,weight,status,stream,byte,ordinal,source,str(excerpt)[:MAX_TEXT],version,valid_from,valid_to,js(qualifiers or {}))
  old=self.db.execute("SELECT scope,subject,predicate,object,negative,trust,weight,status,stream,byte,ordinal,source,excerpt,version,valid_from,valid_to,qualifiers FROM r6_assertions WHERE stream=? AND byte=? AND ordinal=?",(stream,byte,ordinal)).fetchone()
  if old:
   if old!=row:raise ValueError("Record identity collision")
   return False
  self.db.execute("INSERT INTO r6_assertions(scope,subject,predicate,object,negative,trust,weight,status,stream,byte,ordinal,source,excerpt,version,valid_from,valid_to,qualifiers) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",row)
  bump(self.db);metric(self.db,stream,"assertions");return True
 def review_assertion(self,*,target_stream,target_byte,target_ordinal=0,verdict,confidence,reason="",scope="global",source,stream,byte,ordinal=0,trust=.95):
  require_tx(self.db);scope=normalize(scope);source=normalize(source)
  if verdict not in {"support","contradict","uncertain"}:raise ValueError("Invalid review verdict")
  score=finite(confidence)*finite(trust)
  row=self.db.execute("SELECT id,source FROM r6_assertions WHERE scope=? AND stream=? AND byte=? AND ordinal=?",(scope,target_stream,target_byte,target_ordinal)).fetchone()
  if row is None:raise ValueError("Review target not found in scope")
  if row[1]==source:raise ValueError("Source cannot independently review its own assertion; use explicit correction")
  values=(row[0],source,verdict,score,stream,byte,ordinal,str(reason)[:MAX_TEXT])
  old=self.db.execute("SELECT assertion,reviewer,verdict,score,stream,byte,ordinal,reason FROM r6_evidence_reviews WHERE stream=? AND byte=? AND ordinal=?",(stream,byte,ordinal)).fetchone()
  if old:
   if old!=values:raise ValueError("Review identity collision")
   return False
  self.db.execute("INSERT INTO r6_evidence_reviews(assertion,reviewer,verdict,score,stream,byte,ordinal,reason) VALUES(?,?,?,?,?,?,?,?)",values)
  bump(self.db);metric(self.db,stream,"evidence_reviews");return True
 def _review_weights(self,vals):
  if not vals or not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='r6_evidence_reviews'").fetchone():return
  if not self.db.execute("SELECT 1 FROM r6_evidence_reviews LIMIT 1").fetchone():return
  ids=[v["id"] for v in vals];reviews=defaultdict(list)
  for i in range(0,len(ids),256):
   part=ids[i:i+256];marks=",".join("?" for _ in part)
   rows=self.db.execute("SELECT assertion,reviewer,verdict,score FROM r6_evidence_reviews WHERE id IN (SELECT max(id) FROM r6_evidence_reviews WHERE assertion IN ("+marks+") GROUP BY assertion,reviewer)",part)
   for a,reviewer,verdict,score in rows:reviews[a].append(dict(reviewer=reviewer,verdict=verdict,score=score))
  for v in vals:
   ev=reviews.get(v["id"])
   if not ev:continue
   pos=1-math.prod(1-x["score"] for x in ev if x["verdict"]=="support")
   neg=1-math.prod(1-x["score"] for x in ev if x["verdict"]=="contradict")
   v["raw_weight"]=v["weight"];v["reviews"]=ev[:20]
   v["review_conflict"]=pos>=.5 and neg>=.5
   v["weight"]=max(0,min(1,v["weight"]*(1-.8*neg)+(1-v["weight"])*.5*pos))
 def canonical(self,id,scope):
  key,label,kind=self.entity(id)
  if kind=="entity":
   rows=self.db.execute("SELECT DISTINCT node FROM r6_aliases WHERE scope=? AND alias=?",(scope,key)).fetchall()
   if len(rows)==1:return rows[0][0]
  return id
 def equivalents(self,id,scope):
  id=self.canonical(id,scope)
  ids=[id]
  for (v,) in self.db.execute("""SELECT n.id FROM r6_nodes n JOIN r6_aliases a ON a.alias=n.key WHERE n.kind='entity' AND a.scope=? AND a.node=? AND NOT EXISTS (SELECT 1 FROM r6_aliases b WHERE b.scope=a.scope AND b.alias=a.alias AND b.node<>a.node) LIMIT 128""",(scope,id)):
   if v not in ids:ids.append(v)
  return ids
 def _rows(self,s,p,scope,at=None,qualifiers=None,prior=False):
  at=int(time.time()) if at is None else timestamp(at)
  ids=self.equivalents(s,scope)
  placeholders=",".join("?" for _ in ids)
  rows=self.db.execute("SELECT id,object,negative,trust,weight,status,source,version,valid_from,valid_to,qualifiers,excerpt,stream,byte FROM r6_assertions WHERE scope=? AND subject IN ("+placeholders+") AND predicate=? AND status='verified' ORDER BY id DESC",(scope,*ids,p)).fetchall()
  vals=[dict(zip("id object negative trust weight status source version valid_from valid_to qualifiers excerpt stream byte".split(),x)) for x in rows]
  vals=[v for v in vals if v["status"]=="verified" and (v["valid_from"] is None or v["valid_from"]<=at)]
  if qualifiers is not None:vals=[v for v in vals if all(json.loads(v["qualifiers"]).get(k)==x for k,x in qualifiers.items())]
  if not prior:vals=[v for v in vals if v["valid_to"] is None or v["valid_to"]>at]
  versions=sorted({v["version"] for v in vals if v["version"] is not None},reverse=True)
  if prior:
   if len(versions)<2:return []
   vals=[v for v in vals if v["version"]==versions[1]]
  elif versions:vals=[v for v in vals if v["version"]==versions[0]]
  for v in vals:v["object"]=self.canonical(v["object"],scope)
  self._review_weights(vals)
  return vals
 def resolve_ids(self,s,p,scope="global",at=None,qualifiers=None,prior=False):
  empty=lambda stop:dict(stop=stop,values=[],confidence=0.0,trace=[])
  if s is None or p is None:return empty("unknown")
  rows=self._rows(s,p,scope,at,qualifiers,prior)
  if not rows:return empty("unknown")
  if any(v.get("review_conflict") for v in rows):return dict(empty("conflict"),trace=rows[:20])
  # Do not combine different qualified contexts without a specified scope.
  qsets={v["qualifiers"] for v in rows}
  if qualifiers is None and len(qsets)>1:return dict(empty("ambiguous"),trace=rows[:20])
  pos=defaultdict(dict);neg=defaultdict(dict)
  # Independent source votes only; repeated data cannot inflate trust.
  for v in rows:
   score=v["trust"]*v["weight"]
   dest=neg if v["negative"] else pos
   dest[v["object"]][v["source"]]=max(score,dest[v["object"]].get(v["source"],0))
  def strength(d):return 1-math.prod(1-v for v in d.values())
  scores={o:strength(src) for o,src in pos.items()}
  for o in list(scores):
   n=strength(neg.get(o,{}))
   if n>=.5 and scores[o]>=.5:return dict(empty("conflict"),trace=rows[:20])
   scores[o]=max(0,scores[o]-n)
  viable=sorted(((v,o) for o,v in scores.items() if v>=.45),reverse=True)
  if not viable:return dict(empty("unknown"),trace=rows[:20])
  card=self.db.execute("SELECT cardinality FROM r6_predicates WHERE id=?",(p,)).fetchone()[0]
  if card=="one" and len(viable)>1:
   if viable[0][0]<.8 or viable[0][0]-viable[1][0]<.25:return dict(empty("ambiguous"),trace=rows[:20])
   viable=viable[:1]
  return dict(stop="supported",values=[o for _,o in viable],confidence=min(x for x,_ in viable),trace=[x for x in rows if x["object"] in {o for _,o in viable} and not x["negative"]][:20])
 def resolve(self,subject,relation,scope="global",at=None,qualifiers=None,prior=False):
  z=self.resolve_ids(self.locate(subject,scope),self.pred_id(relation),normalize(scope),at,qualifiers,prior)
  out=[self.entity(i)[1] for i in z["values"]]
  return dict(z,answer="; ".join(out),labels=out,method="evidence")
 def check(self,subject,relation,value,scope="global",at=None,qualifiers=None):
  s=self.locate(subject,scope);p=self.pred_id(relation);o=self.locate(value,scope)
  if s is None or p is None or o is None:return None
  rows=self._rows(s,p,scope,at,qualifiers)
  if qualifiers is None and len({r["qualifiers"] for r in rows})>1:return None
  if any(r["object"]==o and r.get("review_conflict") for r in rows):return dict(answer="",stop="conflict",method="conflicting independent reviews",confidence=0,trace=rows[:20])
  scores=[{},{}]
  for row in rows:
   if row["object"]!=o:continue
   d=scores[row["negative"]];d[row["source"]]=max(d.get(row["source"],0),row["trust"]*row["weight"])
  pos,neg=[1-math.prod(1-v for v in d.values()) for d in scores]
  if pos>=.45 and neg>=.45:return dict(answer="",stop="conflict",method="explicit polarity",confidence=0,trace=rows[:20])
  if neg>=.5 and pos<.45:return dict(answer="no",stop="supported",method="explicit negative evidence",confidence=neg,trace=rows[:20],labels=["no"])
  return None
 def matches(self,predicate,subject=None,value=None,scope="global",at=None,limit=256,qualifiers=None):
  p=self.pred_id(predicate)
  if p is None:return []
  # Enumerate candidate subjects by indexed predicate or object; resolve conflicts before matching.
  s=self.locate(subject,scope) if subject is not None else None
  if subject is not None and s is None:return []
  o=self.locate(value,scope) if value is not None else None
  # Rules use normalized numbers as text, which may be stored as typed numerical nodes.
  if value is not None and o is None:
   try:o=self.locate(value,scope,"number")
   except ValueError:pass
  if value is not None and o is None:return []
  if s is not None:ids=[s]
  elif o is not None:
   equivalents=self.equivalents(o,scope)
   ids=[x[0] for x in self.db.execute("SELECT DISTINCT subject FROM r6_assertions WHERE scope=? AND predicate=? AND object IN ("+",".join("?" for _ in equivalents)+") LIMIT ?",(scope,p,*equivalents,limit))]
  else:ids=[x[0] for x in self.db.execute("SELECT DISTINCT subject FROM r6_assertions WHERE scope=? AND predicate=? LIMIT ?",(scope,p,limit))]
  ans=[]
  for sid in dict.fromkeys(self.canonical(x,scope) for x in ids):
   z=self.resolve_ids(sid,p,scope,at,qualifiers)
   if z["stop"]!="supported":continue
   for oid in z["values"]:
    if o is None or oid==o:ans.append((self.entity(sid)[0],name(predicate),self.entity(oid)[0],z["confidence"],z["trace"]))
    if len(ans)>=limit:return ans
  return ans
 def features(self,scope,words,predicate,direction,subject,source):
  require_tx(self.db);p=self.predicate(predicate);s=self.locate(subject,scope)
  if s is None:s=self.register(subject)
  pattern=" ".join(words)
  seen=self.db.execute("SELECT 1 FROM r6_patterns WHERE scope=? AND pattern=? AND predicate=? AND direction=? AND subject=? LIMIT 1",(scope,pattern,p,direction,s)).fetchone()
  added=self.db.execute("INSERT OR IGNORE INTO r6_patterns VALUES(?,?,?,?,?,?)",(scope,pattern,p,direction,s,source)).rowcount
  if not added or seen:return
  for w in sorted(set(words)-{"@"}):
   self.db.execute("""INSERT INTO r6_features VALUES(?,?,?,?,?,1) ON CONFLICT(scope,feature,predicate,direction) DO UPDATE SET weight=min(8,weight+excluded.weight),examples=examples+1""",(scope,w,p,direction,1.0))
  bump(self.db)
 def feedback(self,scope,kind,query,expected=None,evidence=None,priority=.5):
  require_tx(self.db);self.db.execute("INSERT INTO r6_feedback(scope,kind,query,expected,evidence,priority) VALUES(?,?,?,?,?,?)",(scope,kind,str(query)[:MAX_TEXT],None if expected is None else str(expected)[:MAX_TEXT],js(evidence or {}),finite(priority)))
 def contrast(self,scope,features,correct,incorrect,direction="forward"):
  require_tx(self.db)
  for r,delta in [(correct,1.0),(incorrect,-1.0)]:
   p=self.predicate(r)
   for f in sorted(set(features))[:64]:
    self.db.execute("""INSERT INTO r6_features VALUES(?,?,?,?,?,1) ON CONFLICT(scope,feature,predicate,direction) DO UPDATE SET weight=max(-8,min(8,weight+excluded.weight)),examples=examples+1""",(scope,normalize(f),p,direction,delta))
  bump(self.db)
