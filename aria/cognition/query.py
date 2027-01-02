"""Structured reasoning, conservative natural-language routing and bounded planning."""
import json,re,collections,time
from .graph import Graph,name,normalize
from .rules import Proof,RuleBank
from .reasoning_ext import (math_route,exact_math,sequence_route,sequence_answer,token_spans,
    evaluate_logic,checked_overlay,commonsense_answer)
from .schema import revision,js
from ..reasoning.language import parse_question
def words(s):return [w for w,_,_ in token_spans(s)[1]]
def mask(question,subject):
 q=words(question);s=words(subject)
 if not s:return None
 found=[i for i in range(len(q)-len(s)+1) if q[i:i+len(s)]==s]
 if len(found)!=1:return None
 i=found[0]
 return q[:i]+["@"]+q[i+len(s):]
def topological(tasks,dependencies):
 if not isinstance(tasks,list) or len(tasks)>128 or any(not isinstance(x,str) for x in tasks) or len(set(tasks))!=len(tasks):raise ValueError("Invalid tasks")
 children={x:set() for x in tasks};ind={x:0 for x in tasks}
 for a,b in dependencies:
  if a not in children or b not in children:raise ValueError("Unknown dependency")
  if b not in children[a]:children[a].add(b);ind[b]+=1
 queue=collections.deque(x for x in tasks if ind[x]==0);order=[]
 while queue:
  a=queue.popleft();order.append(a)
  for b in sorted(children[a]):
   ind[b]-=1
   if not ind[b]:queue.append(b)
 return order if len(order)==len(tasks) else None
def result(answer="",stop="unknown",method="abstain",confidence=0,trace=None,**extra):
 return dict(answer=answer,stop=stop,method=method,confidence=confidence,trace=trace or [],**extra)
def check_plan(engine,query,order,scope,budget,depth):
 """Run a dependency graph of supported read-only queries, failing closed."""
 specs=query["queries"]
 if not order or not isinstance(specs,dict) or set(specs)!=set(order):
  raise ValueError("Each task needs one structured query")
 target=query.get("return_task",order[-1])
 if target not in specs:raise ValueError("Unknown result task")
 parents={task:set() for task in order}
 for a,b in query.get("dependencies",[]):parents[b].add(a)
 def resolve(value,task,answers):
  if isinstance(value,dict):
   if "from_task" in value:
    key=value["from_task"]
    if set(value)!={"from_task"} or not isinstance(key,str) or key not in parents[task]:
     raise ValueError("Input must be a declared dependency")
    return answers[key] if answers is not None else None
   return {k:resolve(v,task,answers) for k,v in value.items()}
  if isinstance(value,list):return [resolve(v,task,answers) for v in value]
  return value
 for task,spec in specs.items():
  if not isinstance(spec,dict) or set(spec)&{"tasks","queries","from_task","skill","assume","conditional","depth"}:
   raise ValueError("Use a single non-hypothetical read-only query per task")
  resolve(spec,task,None)
 if len(order)>budget:return result(stop="budget",plan=order)
 answers={};quality=1.;log=[]
 per_task=budget//len(order)
 for task in order:
  spec=resolve(specs[task],task,answers)
  spec["depth"]=min(depth,per_task)
  answer=engine.ask(spec,scope,budget=per_task,allow_observed=False)
  stop=answer["stop"]
  if stop=="supported":
   if answer.get("hypothetical") or not answer.get("answer"):stop="unknown"
   elif len(answer.get("labels",[]))>1:stop="ambiguous"
  log.append(dict(task=task,stop=stop,method=answer["method"]))
  if stop!="supported":
   return result(stop=stop,method="incomplete query plan",plan=order,steps=log)
  answers[task]=answer["answer"]
  quality=min(quality,answer["confidence"])
 return result(answers[target],"supported","checked query plan",quality,
               plan=order,steps=log,return_task=target)

class Engine:
 def __init__(self,db):
  self.db=db;self.g=Graph(db);self.cache={};self._rev=None
 def _spans(self,q):
  text,spans=token_spans(q)
  tokens=[w for w,_,_ in spans]
  if len(tokens)>48:
   # For long prompts use the learned pattern index, avoiding quadratic spans.
   return tokens,[]
  candidates=[]
  for i in range(len(tokens)):
   for j in range(i+1,len(tokens)+1):
    label=text[spans[i][1]:spans[j-1][2]]
    candidates.append((i,j,label))
  keys=list(dict.fromkeys(s for _,_,s in candidates))
  known=set()
  # Batched indexed membership test; only possible entity spans require lookup.
  for n in range(0,len(keys),256):
   chunk=keys[n:n+256];params=",".join("?" for _ in chunk)
   known.update(x[0] for x in self.db.execute("SELECT DISTINCT key FROM r6_nodes WHERE key IN ("+params+")",chunk))
   known.update(x[0] for x in self.db.execute("SELECT DISTINCT alias FROM r6_aliases WHERE alias IN ("+params+")",chunk))
  return tokens,[x for x in candidates if x[2] in known]
 def parse(self,q,scope="global"):
  tokens,spans=self._spans(q)
  if len(tokens)>48:
   from .ingest import learned_qa_slot
   state,slot=learned_qa_slot(self.db,self.g,q,scope)
   if state=="ambiguous":return None
   if slot and self.g.locate(slot["subject"],scope) is not None:return slot
  candidates=[];valid=[];located={}
  for i,j,subject in spans:
   if subject not in located:located[subject]=self.g.locate(subject,scope)
   if located[subject] is None:continue
   valid.append((i,j,subject))
   pattern=" ".join(tokens[:i]+["@"]+tokens[j:])
   rows=self.db.execute("""SELECT p.key,r.direction,r.subject FROM r6_patterns r JOIN r6_predicates p ON p.id=r.predicate WHERE r.scope=? AND r.pattern=?""",(scope,pattern)).fetchall()
   support=collections.defaultdict(set)
   for p,d,sid in rows:support[(p,d)].add(self.g.canonical(sid,scope))
   for (pred,d),subjects in support.items():
    if len(subjects)>=2:candidates.append((len(subjects),subject,pred,d))
  candidates=sorted(set(candidates),reverse=True)
  if candidates:
   if len(candidates)>1 and candidates[0][0]==candidates[1][0]:return None
   _,subject,p,d=candidates[0];return {"subject":subject,"path":[p],"direction":d}
  # Explicit English grammar remains a bootstrap, never an implicit translation.
  old=parse_question(q)
  if not old:
   match=re.fullmatch(r"where do (.+?) (?:live|reside)",q.strip().rstrip("?"),re.I)
   if match:return {"subject":match[1],"path":["lives_in"]}
   match=re.fullmatch(r"when was (.+?) born",q.strip().rstrip("?"),re.I)
   if match:return {"subject":match[1],"path":["born_in"],"birth_year":True}
  if old:
   subject,path,prior,check=old
   return {"subject":subject,"path":list(path),"prior":prior,"check":check}
  qn=normalize(q.strip().rstrip("?"))
  m=re.fullmatch(r"(?:who|what) (?:is|are) (?:the )?(.+?) of (.+)",qn)
  if m and self.g.pred_id(m[1]) is not None:return {"subject":m[2],"path":[name(m[1])]}
  # Character-level scripts use exact supervised masks only. Shared particles
  # are insufficient evidence for a fuzzy multilingual translation.
  if re.search(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\u0e00-\u0e7f]",q):return None
  scored=[];feature_cache={};distinct_cache={}
  for i,j,subject in valid:
   features=set(tokens[:i]+tokens[j:])
   if not features:continue
   scores=collections.defaultdict(float);support=collections.defaultdict(set)
   for w in features:
    if w not in feature_cache:
     feature_cache[w]=self.db.execute("SELECT p.key,f.direction,f.weight,f.examples FROM r6_features f JOIN r6_predicates p ON p.id=f.predicate WHERE f.scope=? AND f.feature=?",(scope,w)).fetchall()
    for p,d,v,n in feature_cache[w]:
     if n<2:continue
     key=(p,d,w)
     if key not in distinct_cache:
      ids=self.db.execute("""SELECT DISTINCT r.subject FROM r6_patterns r JOIN r6_predicates p ON p.id=r.predicate WHERE r.scope=? AND p.key=? AND r.direction=? AND instr(' '||r.pattern||' ',' '||?||' ')>0""",(scope,p,d,w)).fetchall()
      distinct_cache[key]=len({self.g.canonical(x[0],scope) for x in ids})
     if distinct_cache[key]>=2:
      scores[(p,d)]+=v;support[(p,d)].add(w)
   for (p,d),v in scores.items():
    if len(support[(p,d)])>=2 and v>=4:scored.append((v,subject,p,d))
  scored=sorted(set(scored),reverse=True)
  if scored and (len(scored)==1 or scored[0][0]-scored[1][0]>=2):
   _,subject,p,d=scored[0];return {"subject":subject,"path":[p],"direction":d}
  return None
 def _direct(self,subject,predicate,scope,direction="forward",at=None,qualifiers=None,overlay=(),budget=512,depth=4):
  if direction not in {"forward","inverse"}:raise ValueError("Invalid query direction")
  if direction=="forward" and not overlay:
   z=self.g.resolve(subject,predicate,scope,at,qualifiers)
   if z["stop"] in ("ambiguous","conflict"):return z
   if z["stop"]=="supported":return z
   if z.get("trace"):return z
  if at is not None or qualifiers is not None:
   # Time/qualified inference requires temporal rule semantics, not available yet.
   return result(stop="unknown",method="qualified inference unavailable")
  sid=self.g.locate(subject,scope)
  subject=self.g.entity(sid)[0] if sid is not None else normalize(subject)
  p=Proof(self.g,scope=scope,budget=budget,depth=depth,overlay=overlay)
  solved=p.solve(predicate,subject if direction=="forward" else None,subject if direction=="inverse" else None)
  if p.truncated:return result(stop="budget")
  if not solved:return result(stop="budget" if p.remaining<=0 or p.truncated else ("ambiguous" if p.ambiguous else "unknown"))
  pos=2 if direction=="forward" else 0
  labels={}
  for t,c,trace in solved:
   val=t[pos];k=self.g.locate(val,scope);label=self.g.entity(k)[1] if k else val
   if label not in labels or c>labels[label][0]:labels[label]=(c,trace)
  pred=self.g.pred_id(predicate)
  if direction=="forward" and pred is not None:
   card=self.db.execute("SELECT cardinality FROM r6_predicates WHERE id=?",(pred,)).fetchone()[0]
   if card=="one" and len(labels)>1:return result(stop="ambiguous",trace=[v[1] for v in labels.values()])
  return result("; ".join(sorted(labels)), "supported","hypothetical" if overlay else "proof",min(v[0] for v in labels.values()),[x for v in labels.values() for x in v[1]][:64],labels=sorted(labels),hypothetical=bool(overlay))
 def ask(self,query,scope="global",budget=512,legacy=False,allow_observed=None):
  if type(budget) is not int or budget<1:raise ValueError("Invalid inference budget")
  scope=normalize(scope);rev=(revision(self.db),int(time.time()))
  if self._rev!=rev:self.cache.clear();self._rev=rev
  if allow_observed is None:allow_observed=isinstance(query,str)
  cachekey=js([scope,query,budget,legacy,allow_observed])
  # In-memory dependency cache: all committed knowledge revisions invalidate it.
  # Never cache results inside a writer transaction.
  cacheable=not self.db.in_transaction and not isinstance(query,dict)
  if cacheable and cachekey in self.cache:return json.loads(self.cache[cachekey])
  try:z=self._ask(query,scope,budget)
  except RecursionError:z=result(stop="budget",method="recursive proof depth exhausted")
  if allow_observed and z["stop"]=="unknown" and not z.get("trace") and (not isinstance(query,str) or query.strip()):
   from .adaptive import tentative
   z=tentative(self,query,scope,budget) or z
  if legacy and isinstance(query,str) and z["stop"]=="unknown" and not z.get("trace"):
   from ..reasoning import Evidence,enabled as legacy_enabled
   if legacy_enabled(self.db):
    parsed=self.parse(query,scope)
    blocked=False
    if parsed:
     sid=self.g.locate(parsed["subject"],scope)
     if sid is not None:
      ids=self.g.equivalents(sid,scope);pred=self.g.pred_id(parsed["path"][0])
      blocked=self.db.execute("SELECT 1 FROM r6_assertions WHERE scope=? AND subject IN ("+",".join("?" for _ in ids)+") AND predicate=? AND status='verified' LIMIT 1",(scope,*ids,pred)).fetchone() is not None
    if not blocked:
     old=Evidence(self.db).ask(query,scope)
     if old["stop"] in {"supported","ambiguous","conflict"}:
      z=dict(old,method="legacy R5: "+old["method"],legacy_confidence=old["confidence"],confidence=0.0,verification="legacy_unverified")
  if isinstance(query,str) and z.get('answer') and re.fullmatch(r"when was (.+?) born",query.strip().rstrip("?"),re.I):
   year=re.fullmatch(r"(\d{3,4})(?: in .+)?",z["answer"])
   if year:z["answer"]=year[1]
   else:z=result()
  if z["stop"] in {"ambiguous","conflict"}:z.setdefault("next_step","Clarify the context or provide independent verified evidence.")
  elif z["stop"]=="unknown":z.setdefault("next_step","More verified evidence or a supported query is needed.")
  if cacheable and len(self.cache)<1024:self.cache[cachekey]=js(z)
  return z
 def _ask(self,query,scope,budget):
  if isinstance(query,str):
   if not query.strip():return result()
   computed=math_route(query)
   if computed is not None:return computed
   sequence=sequence_route(query)
   if sequence is not None:return sequence
   query=self.parse(query,scope)
   if not query:return result()
  if not isinstance(query,dict):raise ValueError("Use structured query or string")
  # Let the work budget bound nested proofs unless the caller requests less.
  depth=query.get("depth",budget)
  if type(depth) is not int or depth<0 or ("depth" in query and depth>budget):
   raise ValueError("Reasoning depth must be a nonnegative integer within the search budget")
  if "calculate" in query:
   try:return result(exact_math(query["calculate"]),"supported","built-in exact arithmetic",1)
   except (ValueError,ArithmeticError):return result(method="unsupported or bounded exact arithmetic")
  if "sequence" in query:
   try:return sequence_answer(query["sequence"],db=self.db,family=query.get("family"),scope=scope)
   except (ValueError,ArithmeticError):return result(method="unsupported sequence prefix")
  if "logic" in query or "conditional" in query:
   if "conditional" in query:
    spec=query["conditional"]
    if not isinstance(spec,dict) or set(spec)!={"given","then"}:raise ValueError("Conditional needs given and then")
    expression,premises=spec["then"],spec["given"]
   else:expression,premises=query["logic"],query.get("assume",[])
   overlay,evidence=checked_overlay(self.g,premises,scope)
   if overlay is None:return result(stop="conflict",method="contradictory hypothesis",trace=evidence)
   try:
    z=evaluate_logic(expression,lambda atom:self._ask({"prove":list(atom),"assume":overlay},scope,max(1,budget//8)))
   except (ValueError,ArithmeticError):return result(method="unsupported logic expression")
   z["hypothetical"]=bool(overlay)
   if overlay:z["method"]="hypothetical open-world logic"
   return z
  if "commonsense" in query:
   spec=query["commonsense"]
   if not isinstance(spec,dict) or set(spec)!={"subject","relation","value"}:raise ValueError("Commonsense needs subject,relation,value")
   base=self._ask({"prove":[spec["subject"],spec["relation"],spec["value"]]},scope,budget)
   if base["stop"]!="unknown" or base.get("trace"):return base
   return commonsense_answer(self.g,spec["subject"],spec["relation"],spec["value"],scope,budget)
  if "prove" in query:
   from .rules import triple
   s,r,o=triple(query["prove"])
   polarity=self.g.check(s,r,o,scope)
   if polarity:return polarity
   direct=self.g.resolve(s,r,scope)
   if direct["stop"] in {"ambiguous","conflict"}:return direct
   pid=self.g.pred_id(r)
   if direct["stop"]=="supported" and pid is not None:
    card=self.db.execute("SELECT cardinality FROM r6_predicates WHERE id=?",(pid,)).fetchone()[0]
    if card=="one" and all(normalize(x)!=o for x in direct["labels"]):return result(stop="unknown",trace=direct["trace"])
   proof=Proof(self.g,scope=scope,budget=budget,depth=depth,overlay=query.get("assume",[]))
   found=proof.solve(r,s,o)
   if proof.truncated:return result(stop="budget")
   if not found:return result(stop="budget" if proof.remaining<=0 or proof.truncated else ("ambiguous" if proof.ambiguous else "unknown"))
   t,c,z=max(found,key=lambda x:x[1])
   return result("yes","supported","bounded proof",c,z,conclusion=t,hypothetical=bool(query.get("assume")))
  if "similar_to" in query:
   from .review import neighbors
   items=neighbors(self.g,query["similar_to"],scope,query.get("limit",10))
   return result("; ".join(x["entity"] for x in items),"supported" if items else "unknown","graph-derived similarity",items[0]["similarity"] if items else 0,neighbors=items)
  if "operation" in query:
   ans=RuleBank(self.g).operate(query["operation"],query.get("inputs",[]),scope)
   return result(ans or "","supported" if ans is not None else "unknown","learned operator")
  if "tasks" in query:
   order=topological(query["tasks"],query.get("dependencies",[]))
   if order is not None and "queries" in query:
    return check_plan(self,query,order,scope,budget,depth)
   return result(", ".join(order or []),"supported" if order is not None else "conflict","bounded constraint solver",1 if order is not None else 0,plan=order)
  if "skill" in query:
   row=self.db.execute("SELECT id,preconditions,steps,outcomes FROM r6_skills WHERE scope=? AND key=?",(scope,name(query["skill"]))).fetchone()
   if not row:return result()
   n,good=self.db.execute("SELECT count(*),coalesce(sum(success),0) FROM r6_skill_trials WHERE skill=?",(row[0],)).fetchone()
   return result(" | ".join(json.loads(row[2])),"supported","stored procedure",good/n if n else 0,preconditions=json.loads(row[1]),steps=json.loads(row[2]),expected=json.loads(row[3]),trials=n,requires_permission=True)
  path=query.get("path") or [query.get("relation")]
  if not isinstance(path,list) or not path or not all(isinstance(x,str) for x in path):raise ValueError("Invalid query path")
  if query.get("prior"):
   if len(path)!=1:return result(stop="unknown",method="provide explicit historical timestamp")
   return self.g.resolve(query["subject"],path[0],scope,query.get("at"),query.get("qualifiers"),prior=True)
  if query.get("check") is not None and len(path)==1 and not query.get("assume") and query.get("direction","forward")=="forward":
   negative=self.g.check(query["subject"],path[0],query["check"],scope,query.get("at"),query.get("qualifiers"))
   if negative:return negative
  current=[query["subject"]];trace=[];quality=1;overlay=query.get("assume",[])
  if len(overlay)>64:raise ValueError("Hypothesis budget")
  available=budget
  for i,p in enumerate(path):
   if len(current)>available:return result(stop="budget",trace=trace[:64])
   available-=len(current)
   outputs=[];failure="unknown"
   for s in current:
    z=self._direct(s,p,scope,query.get("direction","forward") if i==0 else "forward",query.get("at"),query.get("qualifiers"),overlay,max(1,budget//max(1,len(path)*len(current))),depth)
    if z["stop"]=="supported":outputs+=z.get("labels",[z["answer"]]);trace+=z.get("trace",[]);quality=min(quality,z["confidence"])
    elif z["stop"] in {"ambiguous","conflict"}:return z
    else:
     trace+=z.get("trace",[])
     if z["stop"]=="budget":failure="budget"
   if failure=="budget":return result(stop="budget",trace=trace[:64])
   if not outputs:return result(stop=failure,trace=trace[:64])
   current=list(dict.fromkeys(outputs))
  if query.get("check") is not None:
   expected=self.g.locate(query["check"],scope)
   hit=any((self.g.locate(x,scope)==expected if expected is not None else normalize(x)==normalize(query["check"])) for x in current)
   if not hit:return result(stop="unknown",trace=trace[:64])
   current=["yes"]
  return result("; ".join(current),"supported","hypothetical" if overlay else "structured reasoning",quality,trace[:64],labels=current,hypothetical=bool(overlay))
