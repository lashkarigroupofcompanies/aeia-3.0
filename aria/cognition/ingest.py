"""Typed, provenance-preserving online semantic training. Untrusted prose is not truth."""
import json,re
from .schema import enabled,require_tx,bump,metric,js
from .graph import Graph,normalize,name,finite
from .rules import RuleBank
from .query import Engine,mask,words
from ..reasoning.language import extract
KINDS={"text","passage","mixed","sentence","node","predicate","fact","qa","rule_example","sequence_example","evidence_review","rule","alias","contrast","skill","skill_trial","feedback","concept"}
def record_kind(record,kind):
 if not isinstance(record,dict):raise ValueError("Structured record must be object")
 k=record.get("type",kind)
 if k not in KINDS-{"text","mixed"} or (kind not in {"mixed",k}):raise ValueError("Record type disagrees with manifest")
 return k
def learned_qa_slot(db,g,question,scope):
 """Recover an unseen entity from an exact trusted teaching mask.

 Requires two distinct canonical teaching subjects, a unique route/slot,
 and at least two context tokens. Does not perform fuzzy translation.
 """
 from .reasoning_ext import token_spans
 if not question.strip() or not db.execute("SELECT 1 FROM r6_patterns WHERE scope=? LIMIT 1",(scope,)).fetchone():return "none",None
 text,spans=token_spans(question)
 tokens=[w for w,_,_ in spans]
 if not 3<=len(tokens)<=48 or "@" in tokens:return "none",None
 slots={}
 for i in range(len(tokens)):
  for j in range(i+1,min(len(tokens),i+12)+1):
   if len(tokens)-(j-i)<2:continue
   key=" ".join(tokens[:i]+["@"]+tokens[j:])
   # Keep exact source span; mask() below rejects repeated subject slots.
   slots[key]=text[spans[i][1]:spans[j-1][2]]
 support={};canonical={};matches=set();keys=list(slots)
 for offset in range(0,len(keys),256):
  chunk=keys[offset:offset+256];marks=",".join("?" for _ in chunk)
  rows=db.execute("""SELECT DISTINCT r.pattern,p.key,r.direction,r.subject FROM r6_patterns r
   JOIN r6_predicates p ON p.id=r.predicate WHERE r.scope=? AND r.pattern IN ("""+marks+")",(scope,*chunk))
  for pattern,p,d,sid in rows:
   route=(pattern,p,d)
   seen=support.setdefault(route,set())
   if len(seen)>=2:continue
   if sid not in canonical:canonical[sid]=g.canonical(sid,scope)
   seen.add(canonical[sid])
   if len(seen)==2:
    subject=slots[pattern]
    # A mask matching the same label more than once is not a unique slot.
    masked=mask(question,subject)
    if masked is not None and " ".join(masked)==pattern:matches.add((pattern,subject,p,d))
    if len(matches)>1:return "ambiguous",None
 if not matches:return "none",None
 _,s,p,d=next(iter(matches))
 aliases=db.execute("SELECT DISTINCT node FROM r6_aliases WHERE scope=? AND alias=? LIMIT 2",(scope,s)).fetchall()
 if len(aliases)>1:return "ambiguous",None
 return "learned",{"subject":s,"path":[p],"direction":d}
def ingest(db,record,*,kind,stream,byte,scope="global",trust=.65,ordinal=0,source_id=None):
 require_tx(db);g=Graph(db);trust=finite(trust)
 if kind not in KINDS:raise ValueError("Unknown record type")
 scope=normalize(scope);source=normalize(source_id or stream)
 if kind=="text":
  # Fast rejection of most ordinary documents. Plain text is observed evidence;
  # source quality is not silently converted to verified factual truth.
  if not isinstance(record,str):raise ValueError("Text record expected")
  if len(record)>8192 or not re.search(r"\b(?:capital|holds?|opens?|lives?|located|born|works?|speaks?|owns?|borrows?|colour|color|mentor|coach|manager)\b",record,re.I):return 0
  count=0
  for n,f in enumerate(extract(record,scope)):
   subj=normalize(f.subject)
   if subj in {"be","get","keep","stay","make","go","come"} or re.match(r"^(?:each|every|some|any|a fictional|the fictional)\b",subj):
    metric(db,stream,"rejected_extraction");continue
   count+=g.add(f.subject,f.relation,f.value,scope=scope,stream=stream,byte=byte,ordinal=ordinal+n,trust=trust,weight=.55,status="observed",negative=f.negative,excerpt=f.text,source=source)
  return count
 k=record_kind(record,kind);record=dict(record);record.pop("type",None)
 supplied_scope=normalize(record.pop("scope",scope))
 if supplied_scope!=scope:raise ValueError("Record scope differs from manifest")
 trusted=trust>=.8;status="verified" if trusted else "observed"
 # Provenance identity is supplied by the immutable manifest, never the record.
 if k=="passage":
  if set(record)!={"text"} or not isinstance(record["text"],str):raise ValueError("Passage requires text only")
  return ingest(db,record["text"],kind="text",stream=stream,byte=byte,scope=scope,trust=trust,ordinal=ordinal,source_id=source)
 if k=="node":
  if not trusted or set(record)-{"value","kind"}:raise ValueError("Trusted typed node required")
  g.register(record["value"],record.get("kind"));bump(db);metric(db,stream,"nodes");return 1
 if k=="predicate":
  if not trusted or set(record)-{"name","cardinality","domain","range_type"}:raise ValueError("Trusted relation declaration required")
  types={"entity","concept","event","text","number","boolean",None}
  if record.get("domain") not in types or record.get("range_type") not in types:raise ValueError("Unknown relation type")
  g.predicate(record["name"],record.get("cardinality"),record.get("domain"),record.get("range_type"));bump(db);metric(db,stream,"predicates");return 1
 if k=="sentence":
  if not trusted or set(record)!={"text"}:raise ValueError("Sentence requires a trusted manifest and text only")
  if not isinstance(record["text"],str) or len(record["text"])>4096:raise ValueError("Invalid sentence")
  facts=list(extract(record["text"],scope))
  if len(facts)!=1:raise ValueError("Sentence must express exactly one supported fact; otherwise use explicit fact")
  f=facts[0];subj=normalize(f.subject)
  if subj in {"be","get","keep","stay","make","go","come"} or re.match(r"^(?:each|every|some|any|a fictional|the fictional)\b",subj):raise ValueError("Unsupported generic or imperative sentence")
  return int(g.add(f.subject,f.relation,f.value,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,weight=.85,status=status,negative=f.negative,excerpt=f.text,source=source))
 if k=="fact":
  allowed={"subject","relation","value","negative","weight","version","valid_from","valid_to","qualifiers","subject_kind","value_kind","cardinality","excerpt"}
  if set(record)-allowed:raise ValueError("Unexpected fact field")
  for field in ("subject","relation","value"):
   if field not in record:raise ValueError("Missing fact field")
  return int(g.add(**record,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,status=status,source=source))
 if k=="qa":
  q=record["question"];a=record["answer"]
  if not isinstance(q,str) or not isinstance(a,str):raise ValueError("QA expects strings")
  semantic=record.get("semantic",True)
  if type(semantic) is not bool:raise ValueError("QA semantic flag must be boolean")
  if not semantic:metric(db,stream,"language_only_qa");return 0
  if not trusted:metric(db,stream,"untrusted_qa");return 0
  s=record.get("subject");p=record.get("relation");direction=record.get("direction","forward");inferred=False
  if (s is None)!=(p is None):raise ValueError("QA subject and relation must be paired")
  if s is None:
   route,parsed=learned_qa_slot(db,g,q,scope) if len(q)<=4096 and len(a)<=4096 else ("none",None)
   inferred=route=="learned"
   if route=="none" and len(q)<=4096 and len(a)<=4096:parsed=Engine(db).parse(q,scope)
   if route=="ambiguous":metric(db,stream,"ambiguous_qa_mask")
   if parsed and len(parsed.get("path",[]))==1 and not parsed.get("prior") and parsed.get("check") is None:
    s,p=parsed["subject"],parsed["path"][0];direction=parsed.get("direction","forward")
  if s is None:
   metric(db,stream,"unparsed_qa")
   # Store a bounded review sample instead of duplicating millions of raw QA rows.
   n=db.execute("SELECT count(*) FROM (SELECT id FROM r6_feedback WHERE scope=? AND kind='unparsed_qa' LIMIT 256)",(scope,)).fetchone()[0]
   if n<256:g.feedback(scope,"unparsed_qa",q,a,priority=.7)
   return 0
  if direction not in {"forward","inverse"}:raise ValueError("Invalid QA direction")
  n=g.add(s if direction=="forward" else a,p,a if direction=="forward" else s,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,status=status,source=source,weight=.85,excerpt=q+" | "+a,cardinality=record.get("cardinality"))
  pattern=mask(q,s)
  # Exact-mask auto-ingestion is not a new independent teaching annotation.
  if pattern and not inferred:g.features(scope,pattern,p,direction,s,source)
  if inferred:metric(db,stream,"exact_mask_qa")
  metric(db,stream,"qa");return int(n)
 if k in {"rule_example","sequence_example","evidence_review","rule","alias","contrast","concept","skill"} and not trusted:raise ValueError("This structured operation requires a trusted manifest")
 if k=="evidence_review":
  allowed={"target_stream","target_byte","target_ordinal","verdict","confidence","reason"}
  if set(record)-allowed:raise ValueError("Invalid evidence review fields")
  return int(g.review_assertion(**record,scope=scope,source=source,stream=stream,byte=byte,ordinal=ordinal,trust=trust))
 if k=="sequence_example":
  from .reasoning_ext import record_sequence_example
  return int(record_sequence_example(db,record,stream=stream,byte=byte,ordinal=ordinal,scope=scope))
 if k=="rule_example":
  pos=record.get("positive",True);payload={x:record[x] for x in ("premises","inputs","output") if x in record}
  RuleBank(g).record(record["family"],payload,stream=stream,byte=byte,ordinal=ordinal,scope=scope,positive=pos);return 1
 if k=="rule":
  RuleBank(g).explicit(record["family"],record["program"],source,scope);metric(db,stream,"explicit_rule");return 1
 if k=="alias":
  g.alias(record["alias"],record["target"],source,scope);return 1
 if k=="contrast":
  g.contrast(scope,words(record["question"]),record["correct_relation"],record["incorrect_relation"],record.get("direction","forward"));return 1
 if k=="concept":
  # A concept is a hypothesis unless its relations are subsequently evidenced.
  node=g.register(record["name"],"concept");bump(db);metric(db,stream,"concepts");return 1
 if k=="skill":
  pre=record.get("preconditions",[]);steps=record["steps"];out=record.get("expected",[])
  if not all(isinstance(x,list) and len(x)<=64 and all(isinstance(s,str) and len(s)<=4096 for s in x) for x in (pre,steps,out)) or not steps:raise ValueError("Invalid procedure")
  db.execute("INSERT OR IGNORE INTO r6_skills(key,scope,preconditions,steps,outcomes,source) VALUES(?,?,?,?,?,?)",(name(record["name"]),scope,js(pre),js(steps),js(out),source));bump(db);return 1
 if k=="skill_trial":
  if not trusted or type(record.get("success")) is not bool:raise ValueError("Trusted outcome required")
  x=db.execute("SELECT id FROM r6_skills WHERE scope=? AND key=?",(scope,name(record["name"]))).fetchone()
  if not x:raise ValueError("Unknown skill")
  db.execute("INSERT INTO r6_skill_trials(skill,success,observation,source) VALUES(?,?,?,?)",(x[0],int(record["success"]),str(record.get("observation",""))[:4096],source));bump(db);return 1
 if k=="feedback":
  g.feedback(scope,record.get("kind","error"),record["question"],record.get("expected"),record.get("evidence"),record.get("priority",.5));return 1
 raise ValueError("Unsupported record")
def consolidate(db,scope="global",limit=100):
 """Review candidates, not destructive rewrites. Explicitly user-validated later."""
 require_tx(db);g=Graph(db);out=[]
 rows=db.execute("""SELECT a.subject,group_concat(DISTINCT p.key) FROM r6_assertions a JOIN r6_predicates p ON p.id=a.predicate WHERE a.scope=? AND a.status='verified' AND a.negative=0 GROUP BY a.subject LIMIT ?""",(scope,min(1000,limit*10))).fetchall()
 groups={}
 for s,signature in rows:
  sig=tuple(sorted(signature.split(",")))
  if len(sig)>=2:groups.setdefault(sig,[]).append(g.entity(s)[1])
 for sig,entities in groups.items():
  if len(entities)>=2:
   item={"relations":sig,"entities":entities[:32]};out.append(item)
   g.feedback(scope,"concept_candidate",str(sig),evidence=item,priority=.55)
  if len(out)>=limit:break
 return out
def learning_queue(db,scope="global",limit=20):
 return db.execute("SELECT id,kind,query,expected,priority FROM r6_feedback WHERE scope=? AND completed=0 ORDER BY priority DESC,id LIMIT ?",(scope,min(100,max(1,limit)))).fetchall()
