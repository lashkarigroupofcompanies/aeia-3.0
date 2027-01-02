"""Bounded variable-binding rule induction; no arbitrary code execution."""
from itertools import combinations,permutations
from collections import defaultdict
import json,re,math
from decimal import Decimal,localcontext,InvalidOperation
from .schema import require_tx,bump,js,metric
from .graph import normalize,name,Graph
MAX_BODY=3
MAX_RULES=64
MAX_CANDIDATES=1024
def triple(t):
 if not isinstance(t,(list,tuple)) or len(t)!=3:raise ValueError("Triple must be [subject, predicate, object]")
 if any(not isinstance(x,(str,int,float,Decimal,bool)) for x in t):raise ValueError("Triple terms must be scalar")
 return (normalize(str(t[0])),name(str(t[1])),normalize(str(t[2])))
def variable(s):return bool(re.fullmatch(r"\$[0-9]+",s))
def match(pattern,concrete,binding):
 if pattern[1]!=concrete[1]:return None
 b=dict(binding)
 for i in (0,2):
  x,y=pattern[i],concrete[i]
  if variable(x):
   if x in b and b[x]!=y:return None
   b[x]=y
  elif x!=y:return None
 return b
def apply(t,b):return (b.get(t[0],t[0]),t[1],b.get(t[2],t[2]))
def validate(program):
 if not isinstance(program,dict) or set(program)!={"head","body"}:raise ValueError("Rule expects head and body")
 h=triple(program["head"]);body=tuple(triple(x) for x in program["body"])
 if not body:raise ValueError("Rule body is empty")
 if h in body:raise ValueError("Tautological rule")
 bound={x for a in body for x in (a[0],a[2]) if variable(x)}
 if any(variable(x) and x not in bound for x in (h[0],h[2])):raise ValueError("Unbound head variable")
 return {"head":h,"body":body}
def candidates(premises,head):
 # Anti-unification of a small evidence subgraph. Both entity positions are
 # abstracted into variables; relation names are never hardcoded.
 if not premises:raise ValueError("Empty premise list")
 # For large sets, induce the shortest connecting chain in linear space.
 # Avoid enumerating every permutation of an entire long example.
 if len(premises)>MAX_BODY:
  from collections import deque
  edges=defaultdict(list)
  for a,r,b in sorted(set(map(tuple,premises))):
   if (a,r,b)==tuple(head):continue
   edges[a].append((b,(a,r,b)))
   edges[b].append((a,(a,r,b)))
  start,end=head[0],head[2]
  parent={start:None}
  queue=deque([start])
  while queue and end not in parent:
   x=queue.popleft()
   for y,edge in edges[x]:
    if y not in parent:
     parent[y]=(x,edge)
     queue.append(y)
  if end not in parent or start==end:
   if len(premises)>6:return set()
   end=start
  path=[]
  x=end
  while x!=start:
   x,edge=parent[x]
   path.append(edge)
  labels={}
  def abstract(atom):
   a,r,b=atom
   for v in (a,b):labels.setdefault(v,"$"+str(len(labels)))
   return labels[a],r,labels[b]
  body=[abstract(t) for t in reversed(path)]
  if body and (len(body)>MAX_BODY or len(premises)>6):return {js({"body":body,"head":abstract(head)})}
 out=set()
 for k in range(1,min(MAX_BODY,len(premises))+1):
  for subset in combinations(premises,k):
   for order in permutations(subset):
    labels={}
    def atom(t):
     a,r,b=t
     for z in (a,b):
      if z not in labels:labels[z]="$"+str(len(labels))
     return (labels[a],r,labels[b])
    body=tuple(atom(t) for t in order)
    if head[0] not in labels or head[2] not in labels:continue
    h=(labels[head[0]],head[1],labels[head[2]])
    if h not in body:out.add(js({"head":h,"body":body}))
 if len(out)>MAX_CANDIDATES:raise ValueError("Rule hypothesis limit exceeded")
 return out
def predicts(program,premises,output):
 binds=[{}]
 for atom in program["body"]:
  nxt=[]
  for b in binds:
   for t in premises:
    z=match(atom,t,b)
    if z is not None:nxt.append(z)
    if len(nxt)>=256:break
   if len(nxt)>=256:break
  binds=nxt
 return any(apply(program["head"],b)==tuple(output) for b in binds)
def canonical_num(x):
 d=Decimal(str(x))
 if not d.is_finite() or abs(d.adjusted())>30 or len(d.as_tuple().digits)>128:raise ValueError("Numeric range")
 return format(d.normalize(),"f")
def execute_operator(op,inputs):
 # Small generic operator language. Selecting an operation is learned separately.
 try:
  if not isinstance(inputs,(tuple,list)) or not 1<=len(inputs)<=2 or any(not isinstance(x,(str,int,float,Decimal,bool)) or len(str(x))>128 for x in inputs):return None
  if op=="reverse" and len(inputs)==1:return str(inputs[0])[::-1]
  if op=="length" and len(inputs)==1:return str(len(str(inputs[0])))
  if op=="identity" and len(inputs)==1:return normalize(str(inputs[0]))
  if len(inputs)!=2:return None
  with localcontext() as ctx:
   ctx.prec=40;a,b=(Decimal(canonical_num(x)) for x in inputs)
   functions={"add":lambda:a+b,"sub":lambda:a-b,"mul":lambda:a*b,"div":lambda:a/b,"min":lambda:min(a,b),"max":lambda:max(a,b),"greater":lambda:str(a>b).lower(),"equal":lambda:str(a==b).lower()}
   if op not in functions:return None
   z=functions[op]();return z if isinstance(z,str) else canonical_num(z)
 except (ArithmeticError,ValueError,InvalidOperation):return None
OPS=("add","sub","mul","div","min","max","greater","equal","reverse","length","identity")

# Each raw record remains in r6_examples. The materialized unique relation and
# counters make fitting linear in distinct examples * fixed candidate count,
# instead of rescanning the corpus per row. All writes join the caller's tx.
_RULE_DDL=(
 """CREATE TABLE IF NOT EXISTS r6_rule_unique_examples(scope TEXT NOT NULL,family TEXT NOT NULL,payload TEXT NOT NULL,positive INTEGER NOT NULL CHECK(positive IN (0,1)),first_id INTEGER NOT NULL,PRIMARY KEY(scope,family,payload,positive)) WITHOUT ROWID""",
 """CREATE INDEX IF NOT EXISTS r6_rule_unique_order ON r6_rule_unique_examples(scope,family,first_id)""",
 """CREATE TABLE IF NOT EXISTS r6_rule_families(scope TEXT NOT NULL,family TEXT NOT NULL,mode TEXT NOT NULL CHECK(mode IN ('operator','relation')),positives INTEGER NOT NULL,negatives INTEGER NOT NULL,PRIMARY KEY(scope,family)) WITHOUT ROWID""",
 """CREATE TABLE IF NOT EXISTS r6_rule_candidates(scope TEXT NOT NULL,family TEXT NOT NULL,program TEXT NOT NULL,support INTEGER NOT NULL,negative_hits INTEGER NOT NULL,PRIMARY KEY(scope,family,program)) WITHOUT ROWID""",
 """CREATE INDEX IF NOT EXISTS r6_examples_family ON r6_examples(scope,family,id)""",
 """CREATE INDEX IF NOT EXISTS r6_rule_active_family ON r6_rules(scope,status,family,confidence DESC,id)""",
)
def _mode(ex):
 return "operator" if "inputs" in ex else "relation"
def _clean(payload):
 if not isinstance(payload,dict):raise ValueError("Rule example must be object")
 if set(payload)=={"inputs","output"}:
  ins=payload["inputs"];out=payload["output"]
  scalar=(str,int,float,Decimal,bool)
  if not isinstance(ins,list) or not 1<=len(ins)<=2 or any(not isinstance(x,scalar) or len(str(x))>128 for x in ins) or not isinstance(out,scalar):
   raise ValueError("Invalid operator example")
  return {"inputs":[str(x) for x in ins],"output":normalize(str(out))}
 if set(payload)!={"premises","output"}:raise ValueError("Rule example needs inputs/output or premises/output")
 if not isinstance(payload["premises"],list) or not payload["premises"]:raise ValueError("Invalid premise size")
 clean={"premises":[triple(t) for t in payload["premises"]],"output":triple(payload["output"])}
 if any(variable(v) for t in [*clean["premises"],clean["output"]] for v in t):
  raise ValueError("Teaching examples must be ground triples")
 return clean
def _distinct_payload(ex):
 # Premise conjunction order and repeated copies of the same premise cannot
 # manufacture extra independent demonstrations. Raw records still retain
 # their original normalized ordering and identity in r6_examples.
 if "premises" in ex:
  ex={"premises":sorted({tuple(t) for t in ex["premises"]}),"output":ex["output"]}
 return js(ex)
def _fits(program,ex):
 if "op" in program:
  return "inputs" in ex and execute_operator(program["op"],ex["inputs"])==ex["output"]
 return "premises" in ex and predicts(program,[tuple(x) for x in ex["premises"]],tuple(ex["output"]))
def _canonical_program(program):
 # The ordering of a conjunction and its variable names don't constitute a
 # second hypothesis. Pick one deterministic alpha-equivalent representation.
 if "op" in program:return js(program)
 forms=[]
 # Long chains already have head-to-tail traversal order.
 orders=permutations(program["body"]) if len(program["body"])<=MAX_BODY else (program["body"],)
 for order in orders:
  labels={}
  def convert(t):
   a,r,b=t
   for val in (a,b):
    if variable(val) and val not in labels:labels[val]="$"+str(len(labels))
   return [labels.get(a,a),r,labels.get(b,b)]
  body=[convert(t) for t in order];head=convert(program["head"])
  forms.append(js({"head":head,"body":body}))
 return min(forms)
class RuleBank:
 def __init__(self,graph):self.g=graph;self.db=graph.db
 def _ensure(self):
  require_tx(self.db)
  if self.db.execute("SELECT 1 FROM sqlite_master WHERE name='r6_rule_families' AND type='table'").fetchone():return
  for sql in _RULE_DDL:self.db.execute(sql)
  # SQLite JSON1 is included in modern Python builds; inference has an
  # equivalent streamed fallback when older builds omit this function.
  try:self.db.execute("CREATE INDEX IF NOT EXISTS r6_rule_active_head ON r6_rules(scope,status,json_extract(program,'$.head[1]'),confidence DESC,id)")
  except Exception as e:
   if "no such function" not in str(e).lower():raise
 def _state(self,family,scope):
  return self.db.execute("SELECT mode,positives,negatives FROM r6_rule_families WHERE scope=? AND family=?",(scope,family)).fetchone()
 def _set_state(self,family,scope,mode,pos,neg):
  self.db.execute("INSERT INTO r6_rule_families VALUES(?,?,?,?,?) ON CONFLICT(scope,family) DO UPDATE SET mode=excluded.mode,positives=excluded.positives,negatives=excluded.negatives",(scope,family,mode,pos,neg))
 def _examples(self,family,scope):
  for raw,p in self.db.execute("SELECT payload,positive FROM r6_rule_unique_examples WHERE scope=? AND family=? ORDER BY first_id",(scope,family)):
   yield json.loads(raw),bool(p)
 def _stats(self,family,scope):
  return self.db.execute("SELECT program,support,negative_hits FROM r6_rule_candidates WHERE scope=? AND family=? ORDER BY program",(scope,family)).fetchall()
 def _build(self,family,scope):
  """Generate the bounded candidate space once from the first positive.
  Negative examples that arrived earlier are all examined as well.
  """
  self.db.execute("DELETE FROM r6_rule_candidates WHERE scope=? AND family=?",(scope,family))
  first=self.db.execute("SELECT payload FROM r6_rule_unique_examples WHERE scope=? AND family=? AND positive=1 ORDER BY first_id LIMIT 1",(scope,family)).fetchone()
  if not first:return
  first=json.loads(first[0])
  if "inputs" in first:
   proposed={js({"op":x}) for x in OPS}
  else:
   proposed=candidates([tuple(x) for x in first["premises"]],tuple(first["output"]))
  # Deduplicate equivalent programs before evaluating their exact support.
  unique=sorted({_canonical_program(json.loads(raw)) for raw in proposed})
  if len(unique)>MAX_CANDIDATES:raise ValueError("Rule hypothesis limit exceeded")
  stats={raw:[json.loads(raw),0,0] for raw in unique}
  for ex,positive in self._examples(family,scope):
   for s in stats.values():
    if _fits(s[0],ex):s[1 if positive else 2]+=1
  self.db.executemany("INSERT INTO r6_rule_candidates VALUES(?,?,?,?,?)",((scope,family,raw,s[1],s[2]) for raw,s in stats.items()))
 def _increment(self,family,scope,ex,positive):
  # A rejected hypothesis remains in the bounded accounting set; its support
  # and negative-hit counts stay exact even after it is no longer eligible.
  changes=[]
  for raw,support,hits in self._stats(family,scope):
   if _fits(json.loads(raw),ex):
    changes.append((support+int(positive),hits+int(not positive),scope,family,raw))
  self.db.executemany("UPDATE r6_rule_candidates SET support=?,negative_hits=? WHERE scope=? AND family=? AND program=?",changes)
 def _sync(self,family,scope,pos,neg,rebuild=False):
  stats=self._stats(family,scope)
  eligible=[raw for raw,support,bad in stats if support==pos and not bad]
  if eligible and "op" not in json.loads(eligible[0]):
   smallest=min(len(json.loads(raw)["body"]) for raw in eligible)
   eligible=[raw for raw in eligible if len(json.loads(raw)["body"])==smallest]
  accepted=eligible[0] if pos>=2 and len(eligible)==1 else None
  if rebuild:self.db.execute("UPDATE r6_rules SET status='rejected' WHERE scope=? AND family=? AND source='induced'",(scope,family))
  rows=[]
  for raw,support,bad in stats:
   status="accepted" if raw==accepted else ("candidate" if support==pos and not bad else "rejected")
   rows.append((scope,family,raw,status,support,bad,support/(pos+neg+1)))
  self.db.executemany("""INSERT INTO r6_rules(scope,family,program,status,support,negative_hits,confidence,source) VALUES(?,?,?,?,?,?,?,'induced') ON CONFLICT(scope,family,program) DO UPDATE SET status=excluded.status,support=excluded.support,negative_hits=excluded.negative_hits,confidence=excluded.confidence WHERE r6_rules.source='induced'""",rows)
 def _explicit_update(self,family,scope,ex,positive):
  # Trusted manual declarations are hypotheses subject to later counterexamples
  # too. A matching negative revokes the declaration, not its provenance.
  if "premises" not in ex:return
  rows=self.db.execute("SELECT id,program,support,negative_hits FROM r6_rules WHERE scope=? AND family=? AND source<>'induced'",(scope,family)).fetchall()
  for rid,p,s,n in rows:
   if not _fits(json.loads(p),ex):continue
   s+=int(positive);n+=int(not positive)
   self.db.execute("UPDATE r6_rules SET status=?,support=?,negative_hits=?,confidence=? WHERE id=?",("rejected" if n else "accepted",s,n,0 if n else .75,rid))
 def _count_program(self,family,scope,program):
  pos=neg=0
  for ex,positive in self._examples(family,scope):
   if _fits(program,ex):
    pos+=int(positive);neg+=int(not positive)
  return pos,neg
 def _rebuild(self,family,scope,mode_hint=None):
  """One-time exact bootstrap from a pre-upgrade ledger, or explicit repair."""
  self.db.execute("DELETE FROM r6_rule_unique_examples WHERE scope=? AND family=?",(scope,family))
  for rid,raw,positive in self.db.execute("SELECT id,payload,positive FROM r6_examples WHERE scope=? AND family=? ORDER BY id",(scope,family)):
   self.db.execute("INSERT OR IGNORE INTO r6_rule_unique_examples VALUES(?,?,?,?,?)",(scope,family,_distinct_payload(json.loads(raw)),positive,rid))
  mode=mode_hint;pos=neg=0
  for ex,positive in self._examples(family,scope):
   m=_mode(ex)
   if mode is None:mode=m
   if mode!=m:raise ValueError("Cannot mix operator and relational examples in one family")
   pos+=int(positive);neg+=int(not positive)
  if mode is None:
   self.db.execute("DELETE FROM r6_rule_families WHERE scope=? AND family=?",(scope,family))
  else:self._set_state(family,scope,mode,pos,neg)
  self._build(family,scope);self._sync(family,scope,pos,neg,rebuild=True)
  for rid,p in self.db.execute("SELECT id,program FROM r6_rules WHERE scope=? AND family=? AND source<>'induced'",(scope,family)).fetchall():
   s,n=self._count_program(family,scope,json.loads(p))
   self.db.execute("UPDATE r6_rules SET status=?,support=?,negative_hits=?,confidence=? WHERE id=?",("rejected" if n else "accepted",s+1,n,0 if n else .75,rid))
  return mode,pos,neg
 def record(self,family,payload,*,stream,byte,ordinal=0,scope="global",positive=True):
  require_tx(self.db);family=name(family);scope=normalize(scope)
  if type(positive) is not bool:raise ValueError("Invalid example polarity")
  if type(byte) is not int or byte<0 or type(ordinal) is not int or ordinal<0:raise ValueError("Invalid example position")
  clean=_clean(payload);mode=_mode(clean);raw=js(clean)
  new=(family,scope,raw,int(positive),stream,byte,ordinal)
  old=self.db.execute("SELECT family,scope,payload,positive,stream,byte,ordinal FROM r6_examples WHERE stream=? AND byte=? AND ordinal=?",(stream,byte,ordinal)).fetchone()
  if old:
   if old!=new:raise ValueError("Example identity collision")
   return self.active(family,scope)
  self._ensure()
  state=self._state(family,scope)
  if state is None:state=self._rebuild(family,scope,mode)
  known,pos,neg=state
  if known!=mode:raise ValueError("Cannot mix operator and relational examples in one family")
  rid=self.db.execute("INSERT INTO r6_examples(family,scope,payload,positive,stream,byte,ordinal) VALUES(?,?,?,?,?,?,?)",new).lastrowid
  distinct=self.db.execute("INSERT OR IGNORE INTO r6_rule_unique_examples VALUES(?,?,?,?,?)",(scope,family,_distinct_payload(clean),int(positive),rid)).rowcount
  bump(self.db);metric(self.db,stream,"rule_examples")
  if not distinct:
   metric(self.db,stream,"rule_duplicate_examples");return self.active(family,scope)
  metric(self.db,stream,"rule_distinct_examples")
  previous_pos=pos;pos+=int(positive);neg+=int(not positive)
  self._set_state(family,scope,mode,pos,neg)
  if positive and not previous_pos:self._build(family,scope)
  elif pos:self._increment(family,scope,json.loads(_distinct_payload(clean)),positive)
  self._sync(family,scope,pos,neg)
  self._explicit_update(family,scope,json.loads(_distinct_payload(clean)),positive)
  return self.active(family,scope)
 def fit(self,family,scope):
  # Explicit deterministic rebuild; normal online updates do not rescan.
  require_tx(self.db);family=name(family);scope=normalize(scope);self._ensure()
  self._rebuild(family,scope);bump(self.db)
  return self.active(family,scope)
 def explicit(self,family,program,source,scope="global"):
  require_tx(self.db);p=validate(program);family=name(family);scope=normalize(scope)
  source=str(source)
  if not source or source=="induced":raise ValueError("Reserved or empty rule source")
  self._ensure()
  if self._state(family,scope) is None and self.db.execute("SELECT 1 FROM r6_examples WHERE scope=? AND family=? LIMIT 1",(scope,family)).fetchone():self._rebuild(family,scope)
  support,bad=self._count_program(family,scope,p)
  status="rejected" if bad else "accepted"
  self.db.execute("""INSERT INTO r6_rules(scope,family,program,status,support,negative_hits,confidence,source) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(scope,family,program) DO UPDATE SET status=excluded.status,support=excluded.support,negative_hits=excluded.negative_hits,confidence=excluded.confidence,source=excluded.source WHERE r6_rules.source='induced'""",(scope,family,js(p),status,support+1,bad,0 if bad else .75,source))
  bump(self.db)
 def active(self,family=None,scope="global",*,predicate=None,_limit=MAX_RULES):
  if type(_limit) is not int or _limit<1:raise ValueError("Invalid rule retrieval budget")
  where="scope=? AND status='accepted'";args=[normalize(scope)]
  if family is not None:where+=" AND family=?";args.append(name(family))
  order=" ORDER BY confidence DESC,id"
  if predicate is None:
   return [(x,json.loads(p),c) for x,p,c in self.db.execute("SELECT id,program,confidence FROM r6_rules WHERE "+where+order+" LIMIT ?",(*args,_limit))]
  target=name(predicate)
  try:
   rows=self.db.execute("SELECT id,program,confidence FROM r6_rules WHERE "+where+" AND json_extract(program,'$.head[1]')=?"+order+" LIMIT ?",(*args,target,_limit))
   return [(x,json.loads(p),c) for x,p,c in rows]
  except Exception as e:
   if "no such function" not in str(e).lower():raise
  # On SQLite builds without JSON1, scan lazily and keep only relevant heads.
  found=[]
  for rid,raw,confidence in self.db.execute("SELECT id,program,confidence FROM r6_rules WHERE "+where+order,tuple(args)):
   p=json.loads(raw)
   if p.get("head",[None,None])[1]==target:found.append((rid,p,confidence))
   if len(found)>=_limit:break
  return found
 def operate(self,family,inputs,scope="global"):
  found=[execute_operator(p["op"],inputs) for _,p,_ in self.active(family,scope) if "op" in p]
  answers={x for x in found if x is not None}
  return next(iter(answers)) if len(answers)==1 else None
def join_order(body,binding):
 """Start with known endpoints, independent of the rule's storage order.

 Every successful match binds both terms. Choose remaining atoms using
 only those guaranteed bindings, never a guessed entity or target label.
 """
 known=set(binding)
 def bound(atom):
  return sum(t in known or not variable(t) for t in (atom[0],atom[2]))
 pending=list(reversed(body))
 while pending:
  # Stored chains usually already start at the requested end.
  if not bound(pending[-1]):
   i=max(range(len(pending)-1,-1,-1),key=lambda j:bound(pending[j]))
   pending[i],pending[-1]=pending[-1],pending[i]
  atom=pending.pop()
  known.update((atom[0],atom[2]))
  yield atom

class Proof:
 def __init__(self,graph,*,scope="global",depth=4,budget=512,overlay=()):
  self.g=graph;self.scope=normalize(scope);self.depth=max(0,depth);self.remaining=max(1,budget)
  self.capacity=self.remaining
  self.bank=RuleBank(graph);self._rule_cache={};self._resolution_cache={};self._row_cache={};self._conflict_cache={};self.truncated=False;self.ambiguous=False
  if not isinstance(overlay,(list,tuple)) or len(overlay)>64:raise ValueError("Hypothesis budget")
  self.overlay=[triple(t) for t in overlay]
 @property
 def rules(self):return self.bank.active(scope=self.scope) # legacy introspection only; proof uses per-head lookup
 def _rules_for(self,predicate):
  if predicate not in self._rule_cache:
   rows=self.bank.active(scope=self.scope,predicate=predicate,_limit=self.capacity+1)
   if len(rows)>self.capacity:self.truncated=True
   self._rule_cache[predicate]=rows[:self.capacity]
  return self._rule_cache[predicate]
 def _spend(self):
  if self.remaining<=0:self.truncated=True;return False
  self.remaining-=1;return True
 def _one(self,predicate):
  pid=self.g.pred_id(predicate)
  if pid is None:return False
  return self.g.db.execute("SELECT cardinality FROM r6_predicates WHERE id=?",(pid,)).fetchone()[0]=="one"
 def _compatible(self,t):
  """No inferred candidate may contradict applicable verified evidence.
  Hypothetical assumptions use the same conservative check and are never persisted.
  """
  if t in self._conflict_cache:return self._conflict_cache[t]
  s,r,o=t
  polarity=self.g.check(s,r,o,self.scope)
  if polarity and (polarity.get("stop")=="conflict" or polarity.get("answer")=="no"):
   self._conflict_cache[t]=False;return False
  # A typed numerical/event label may not be located by a text-only
  # lookup. Check effective verified rows by canonical label as well.
  key=(s,r)
  if key not in self._row_cache:
   sid=self.g.locate(s,self.scope);pid=self.g.pred_id(r)
   self._row_cache[key]=[(normalize(str(self.g.entity(row["object"])[1])),row) for row in self.g._rows(sid,pid,self.scope)] if sid is not None and pid is not None else []
  if self._row_cache[key]:
   support=[{},{}]
   for label,row in self._row_cache[key]:
    if label!=o:continue
    d=support[int(row["negative"])]
    d[row["source"]]=max(d.get(row["source"],0),row["weight"]*row["trust"])
   pos,neg=(1-math.prod(1-v for v in d.values()) for d in support)
   if neg>0:
    self._conflict_cache[t]=False;return False
  if key not in self._resolution_cache:self._resolution_cache[key]=self.g.resolve(s,r,self.scope)
  direct=self._resolution_cache[key]
  allowed=direct["stop"] not in {"conflict","ambiguous"}
  if allowed and direct["stop"]=="supported" and self._one(r):
   # Canonical aliases and matching typed values should not look contradictory.
   ids=direct.get("values",[])
   target=self.g.locate(o,self.scope)
   if target is not None:target=self.g.canonical(target,self.scope)
   allowed=(target is not None and target in ids) or any(normalize(str(label))==o for label in direct.get("labels",[]))
  self._conflict_cache[t]=allowed
  return allowed
 def solve(self,predicate,subject=None,value=None,depth=None,visited=frozenset()):
  depth=self.depth if depth is None else depth;predicate=name(predicate)
  subject=normalize(subject) if subject is not None else None;value=normalize(value) if value is not None else None
  if subject is not None and value is not None and self._one(predicate):
   # An exact-value query must not hide competing inferred values from the
   # same single-valued relation. Compare the bounded complete subject view.
   wide=self.solve(predicate,subject,None,depth,visited)
   val_id=self.g.locate(value,self.scope)
   if val_id is not None:val_id=self.g.canonical(val_id,self.scope)
   out=[]
   for t,c,trace in wide:
    if t[2]==value:out.append((t,c,trace));continue
    got=self.g.locate(t[2],self.scope)
    if val_id is not None and got is not None and self.g.canonical(got,self.scope)==val_id:out.append((t,c,trace))
   return out
  key=(predicate,subject,value)
  if key in visited or not self._spend():return []
  seen=visited|{key};out={};one=self._one(predicate);values={};ambiguous=set()
  def retain(t,quality,trace):
   if one:
    # Do not pick a random conclusion when simultaneously considered
    # derivations yield competing single-valued answers.
    if t[0] in ambiguous:return
    old=values.get(t[0])
    if old is not None and old!=t[2]:
     ambiguous.add(t[0]);out.pop((t[0],t[1],old),None);return
    values[t[0]]=t[2]
   if len(out)>=self.capacity and t not in out:self.truncated=True;return
   if t not in out or out[t][0]<quality:out[t]=(quality,trace[:64])
  coverage={}
  base=self.g.matches(predicate,subject,value,self.scope,limit=self.remaining+1,coverage=coverage)
  if coverage.get("truncated"):self.truncated=True
  # The lookup itself was charged above. Additional alternatives cost work.
  self.remaining=max(0,self.remaining-max(0,len(base)-1))
  for a,r,b,c,trace in base:
   retain((a,r,b),c,[{"type":"assertion","evidence":trace}])
  for t in self.overlay:
   if t[1]==predicate and (subject is None or t[0]==subject) and (value is None or t[2]==value):
    if not self._spend():break
    if self._compatible(t):retain(t,1,[{"type":"hypothesis","triple":t}])
  if depth>0:
   for rid,p,c in self._rules_for(predicate):
    if not self._spend():break
    head=p["head"];b={}
    for i,z in ((0,subject),(2,value)):
     x=head[i]
     if z is not None:
      if variable(x):
       if x in b and b[x]!=z:b=None;break
       b[x]=z
      elif x!=z:b=None;break
    if b is None:continue
    states=[(b,1,[])]
    for atom in join_order(p["body"],b):
     nxt=[]
     for bound,conf,trace in states:
      if self.remaining<=0:self.truncated=True;break
      aa=apply(atom,bound);a=None if variable(aa[0]) else aa[0];v=None if variable(aa[2]) else aa[2]
      for t,quality,steps in self.solve(aa[1],a,v,depth-1,seen):
       nb=match(atom,t,bound)
       if nb is not None:
        if len(nxt)>=self.capacity:self.truncated=True;break
        nxt.append((nb,min(conf,quality),(trace+steps)[:63]))
      if self.truncated:break
     states=nxt
     if not states:break
    for bound,conf,trace in states:
     if not self._spend():break
     t=apply(head,bound)
     if variable(t[0]) or variable(t[2]):continue
     if not self._compatible(t):continue
     retain(t,min(c,conf),trace+[{"type":"rule","id":rid,"program":p}])
  # A partial proof cannot resolve a single-valued predicate: an unvisited
  # branch can establish an equally applicable competing value. Also withhold
  # incomplete single-valued intermediate results from composed proofs.
  if one and self.truncated:out.clear()
  if not visited and ambiguous:self.ambiguous=True
  # Distinguish exhaustion from a fully searched but unsupported result.
  if not out and self.truncated and not visited:self.remaining=0
  return [(t,c,z) for t,(c,z) in out.items()]
