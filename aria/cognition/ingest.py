"""Typed, provenance-preserving online semantic training. Untrusted prose is not truth."""
import json,re
from .schema import enabled,require_tx,bump,metric,js
from .graph import Graph,normalize,name,finite
from .rules import RuleBank
from .query import Engine,mask,words
from ..reasoning.language import extract
KINDS={"instruction","text","passage","mixed","sentence","node","predicate","fact","qa","rule_example","sequence_example","evidence_review","rule","alias","contrast","skill","skill_trial","feedback","concept","emotion"}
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
 if len(tokens)<3 or "@" in tokens:return "none",None
 slots={}
 if len(tokens)>48:
  # Match actual learned masks rather than building every substring of a long record.
  for key, in db.execute("SELECT DISTINCT pattern FROM r6_patterns WHERE scope=?",(scope,)):
   parts=key.split()
   if parts.count("@")!=1 or len(parts)<3 or len(parts)>len(tokens):continue
   i=parts.index("@");j=len(tokens)-len(parts)+i+1
   if tokens[:i]==parts[:i] and tokens[j:]==parts[i+1:]:
    slots[key]=text[spans[i][1]:spans[j-1][2]]
 else:
  for i in range(len(tokens)):
   for j in range(i+1,len(tokens)+1):
    if len(tokens)-(j-i)<2:continue
    key=" ".join(tokens[:i]+["@"]+tokens[j:])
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
def ingest(db,record,*,kind,stream,byte,scope="global",trust=.65,ordinal=0,source_id=None,patterns=None):
 require_tx(db);g=Graph(db);trust=finite(trust)
 if kind not in KINDS:raise ValueError("Unknown record type")
 scope=normalize(scope);source=normalize(source_id or stream)
 if kind=="text":
  if not isinstance(record,str):raise ValueError("Text record expected")
  from .adaptive import observations,templates
  if patterns is None:patterns=templates(db,scope)
  count=0
  for n,(f,support) in enumerate(observations(record,scope,patterns)):
   subj=normalize(f.subject)
   if subj in {"be","get","keep","stay","make","go","come"} or re.match(r"^(?:each|every|some|any|a fictional|the fictional)\b",subj):
    metric(db,stream,"rejected_extraction");continue
   # Prior from observed template support. Source reviews update it at read time.
   prior=(support+1)/(support+2)
   count+=g.add(f.subject,f.relation,f.value,scope=scope,stream=stream,byte=byte,ordinal=ordinal+n,trust=trust,weight=prior,status="observed",negative=f.negative,excerpt=f.text,source=source)
  return count
 k=record_kind(record,kind);record=dict(record);record.pop("type",None)
 supplied_scope=normalize(record.pop("scope",scope))
 if supplied_scope!=scope:raise ValueError("Record scope differs from manifest")
 trusted=trust>=.8;status="verified" if trusted else "observed"
 # Provenance identity is supplied by the immutable manifest, never the record.
 if k=="instruction":
  from .instructions import instruction
  instruction(record)
  metric(db,stream,"instruction_records")
  return 0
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
  if set(record)!={"text"}:raise ValueError("Sentence requires text only")
  if not isinstance(record["text"],str):raise ValueError("Invalid sentence")
  facts=list(extract(record["text"],scope))
  if len(facts)!=1:raise ValueError("Sentence must express exactly one supported fact; otherwise use explicit fact")
  f=facts[0];subj=normalize(f.subject)
  if subj in {"be","get","keep","stay","make","go","come"} or re.match(r"^(?:each|every|some|any|a fictional|the fictional)\b",subj):raise ValueError("Unsupported generic or imperative sentence")
  return int(g.add(f.subject,f.relation,f.value,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,weight=.85,status=status,negative=f.negative,excerpt=f.text,source=source))
 if k=="emotion":
  # Annotated emotional context; the system does not experience these emotions.
  allowed={"subject","label","text","intensity"}
  if set(record)-allowed or not isinstance(record.get("subject"),str) or not isinstance(record.get("label"),str):
   raise ValueError("Emotion annotation requires subject and label")
  label=record["label"].strip()
  if not label or len(label)>128:raise ValueError("Invalid emotion label")
  intensity=record.get("intensity",1.0)
  if isinstance(intensity,bool) or not isinstance(intensity,(int,float)) or not 0<=finite(intensity)<=1:
   raise ValueError("Invalid emotion intensity")
  excerpt=record.get("text","")
  if not isinstance(excerpt,str) or len(excerpt)>4096:raise ValueError("Invalid emotion evidence")
  return int(g.add(record["subject"],"emotion_state",label,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,weight=float(intensity),status=status,source=source,excerpt=excerpt,cardinality="many"))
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
  # Trust affects verification, not whether the decoder or explicit labels learn.
  if not trusted:metric(db,stream,"observed_qa")
  s=record.get("subject");p=record.get("relation");direction=record.get("direction","forward");inferred=False
  if (s is None)!=(p is None):raise ValueError("QA subject and relation must be paired")
  if s is None:
   route,parsed=learned_qa_slot(db,g,q,scope)
   inferred=route=="learned"
   if route=="none":parsed=Engine(db).parse(q,scope)
   if inferred and not trusted:parsed=None  # Do not self-confirm a guessed mask.
   if route=="ambiguous":metric(db,stream,"ambiguous_qa_mask")
   if parsed and len(parsed.get("path",[]))==1 and not parsed.get("prior") and parsed.get("check") is None:
    s,p=parsed["subject"],parsed["path"][0];direction=parsed.get("direction","forward")
  if s is None or not a.strip() or not q.strip():
   metric(db,stream,"unparsed_qa")
   g.feedback(scope,"unparsed_qa",q,a,priority=.7)
   return 0
  if direction not in {"forward","inverse"}:raise ValueError("Invalid QA direction")
  n=g.add(s if direction=="forward" else a,p,a if direction=="forward" else s,scope=scope,stream=stream,byte=byte,ordinal=ordinal,trust=trust,status=status,source=source,weight=.85,excerpt=q+" | "+a,cardinality=record.get("cardinality") if trusted else None)
  pattern=mask(q,s)
  # Exact-mask auto-ingestion is not a new independent teaching annotation.
  if pattern and trusted and not inferred:g.features(scope,pattern,p,direction,s,source)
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
