"""Sparse, graph-derived semantic coordinates and bounded fact review.
Coordinates are computed, not trained neural embeddings; original xyz stays intact.
"""
import math
from .graph import Graph,normalize

def signature(graph,subject,scope="global"):
 s=graph.locate(subject,scope)
 if s is None:return {}
 ids=graph.equivalents(s,scope);out={}
 for p,rel in graph.db.execute("SELECT DISTINCT a.predicate,p.key FROM r6_assertions a JOIN r6_predicates p ON a.predicate=p.id WHERE a.scope=? AND a.status='verified' AND a.subject IN ("+",".join("?" for _ in ids)+") LIMIT 128",(scope,*ids)):
  z=graph.resolve_ids(s,p,scope)
  if z["stop"]!="supported":continue
  out["role:"+rel]=z["confidence"]
  for o in z["values"]:out["value:"+rel+":"+graph.entity(o)[0]]=z["confidence"]
 return out

def neighbors(graph,subject,scope="global",limit=10):
 scope=normalize(scope);v=signature(graph,subject,scope)
 if not v:return []
 roles=[x[5:] for x in v if x.startswith("role:")]
 if not roles:return []
 sid=graph.locate(subject,scope);result=[]
 candidates=graph.db.execute("SELECT DISTINCT a.subject FROM r6_assertions a JOIN r6_predicates p ON a.predicate=p.id WHERE a.scope=? AND a.status='verified' AND p.key IN ("+",".join("?" for _ in roles)+") ORDER BY a.subject LIMIT 512",(scope,*roles)).fetchall()
 for (node,) in candidates:
  if graph.canonical(node,scope)==sid:continue
  label=graph.entity(node)[1];w=signature(graph,label,scope)
  if not w:continue
  score=sum(v[k]*w.get(k,0) for k in v)/(math.sqrt(sum(x*x for x in v.values()))*math.sqrt(sum(x*x for x in w.values())))
  if score>0:result.append({"entity":label,"similarity":round(min(1,score),6),"shared_features":sorted(set(v)&set(w))[:24]})
 return sorted(result,key=lambda x:(-x["similarity"],x["entity"]))[:max(1,min(50,limit))]

def conflicts(db,scope="global",limit=100):
 """Review competing claims, including legacy observations, without mutating DB."""
 g=Graph(db);scope=normalize(scope);out=[]
 groups=db.execute("""SELECT subject,predicate FROM r6_assertions WHERE scope=? GROUP BY subject,predicate HAVING count(DISTINCT object)>1 OR count(DISTINCT negative)>1 ORDER BY subject,predicate LIMIT ?""",(scope,max(1,min(1000,limit)))).fetchall()
 for s,p in groups:
  current=g.resolve_ids(s,p,scope)
  rel=db.execute("SELECT key,cardinality FROM r6_predicates WHERE id=?",(p,)).fetchone()
  evidence=[]
  for oid,status,pol,src in db.execute("SELECT DISTINCT object,status,negative,source FROM r6_assertions WHERE scope=? AND subject=? AND predicate=? ORDER BY object,status LIMIT 32",(scope,s,p)):
   evidence.append({"value":g.entity(oid)[1],"status":status,"negative":bool(pol),"source":src})
  out.append({"subject":g.entity(s)[1],"relation":rel[0],"cardinality":rel[1],"verified_resolution":current["stop"],"claims":evidence})
 return out
