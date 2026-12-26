"""Integrated graph GRU: bounded decoder-only replay and batch accounting.
All state changes run in the SAME Memory.batch transaction as the dataset cursor.
"""
import hashlib,json,math
from .schema import require_tx,js,metric

REPLAY_CAP=2048
REPLAY_ITEM_BYTES=4096
REPLAY_MAX_PER_BATCH=64
def lexical_tokens(record):
 from ..learning import tokenize,ASK,REPLY,END
 if isinstance(record,str):return [*tokenize(record),END]
 q,a=record
 return [ASK,*tokenize(q),REPLY,*tokenize(a),END]

def _source_order(source,seed):
 return hashlib.sha256(f"{seed}:{source}".encode("utf-8")).digest()

def _quotas(groups,budget):
 """Max-min fair bounded counts; small streams retain all available examples."""
 out={};pending=list(groups);budget=max(0,min(int(budget),sum(n for _,n in pending)))
 while pending:
  share,extra=divmod(budget,len(pending))
  small=[(s,n) for s,n in pending if n<=share]
  if small:
   out.update(small);budget-=sum(n for _,n in small)
   pending=[(s,n) for s,n in pending if n>share]
  else:
   out.update((s,min(n,share+int(i<extra))) for i,(s,n) in enumerate(pending));break
 return out

def replay_budget(db,stream,count,rate):
 """Persist eligible-record credit, so small/one-row batches eventually rehearse.
 Capped work per transaction: skipped work (no data/cap) is not backlogged.
 """
 require_tx(db)
 if type(count) is not int or count<0:raise ValueError("Invalid replay record count")
 if not math.isfinite(rate) or not 0<=rate<=.25:raise ValueError("Invalid replay rate")
 from fractions import Fraction
 ratio=Fraction(str(rate))
 old=db.execute("SELECT count FROM r6_metrics WHERE stream=? AND kind='decoder_eligible_records'",(stream,)).fetchone()
 previous=old[0] if old else 0
 eligible=previous+count
 metric(db,stream,"decoder_eligible_records",count)
 return min(REPLAY_MAX_PER_BATCH,int(eligible*ratio)-int(previous*ratio))

def replay_sample(db,stream,offset,num):
 """Rehearse earlier sources fairly, reserving about 20% for current-stream history.
 Stable choices on the same committed DB and batch boundary.
 """
 require_tx(db);num=max(0,min(REPLAY_MAX_PER_BATCH,int(num)))
 if not num:return []
 groups=db.execute("SELECT source,count(*) FROM r6_replay GROUP BY source").fetchall()
 if not groups:return []
 n=sum(x[1] for x in groups);num=min(num,n)
 seed=int.from_bytes(hashlib.sha256((stream+":"+str(offset)).encode()).digest()[:8],"big")
 old=[(s,n) for s,n in groups if s!=stream]
 here=next((n for s,n in groups if s==stream),0)
 if old and here:
  local=min(here,num//5+int(seed%5<num%5))
  prior=min(sum(n for _,n in old),num-local)
  local=min(here,num-prior)
  plan=_quotas(sorted(old,key=lambda x:_source_order(x[0],seed)),num-local)
  plan[stream]=local
 else:
  plan=_quotas(sorted(groups,key=lambda x:_source_order(x[0],seed)),num)
 available=dict(groups);result=[]
 for source,take in plan.items():
  if not take:continue
  start=int.from_bytes(_source_order(source,seed)[:8],"big")%available[source]
  rows=db.execute("SELECT payload FROM r6_replay WHERE source=? ORDER BY key LIMIT ? OFFSET ?",(source,take,start)).fetchall()
  if len(rows)<take:rows+=db.execute("SELECT payload FROM r6_replay WHERE source=? ORDER BY key LIMIT ?",(source,take-len(rows))).fetchall()
  result.extend(rows)
 payload=[json.loads(x[0]) for x in result]
 return [tuple(x) if isinstance(x,list) else x for x in payload]

def retain_replay(db,records,stream):
 """Bounded per-source bottom-hash reservoir, preserving rare dataset coverage."""
 require_tx(db)
 for record in records:
  payload=js(record);raw=payload.encode("utf-8")
  if len(raw)>REPLAY_ITEM_BYTES:continue
  key=hashlib.sha256(raw).hexdigest()
  db.execute("INSERT OR IGNORE INTO r6_replay(key,source,payload) VALUES(?,?,?)",(key,stream,payload))
 groups=db.execute("SELECT source,count(*) FROM r6_replay GROUP BY source").fetchall()
 n=sum(x[1] for x in groups)
 if n>REPLAY_CAP:
  quotas=_quotas(sorted(groups,key=lambda x:_source_order(x[0],0)),REPLAY_CAP)
  for s,n_source in groups:
   trim=n_source-quotas[s]
   if trim:db.execute("DELETE FROM r6_replay WHERE key IN (SELECT key FROM r6_replay WHERE source=? ORDER BY key DESC LIMIT ?)",(s,trim))
 return min(n,REPLAY_CAP)

def bind_mode(db,stream,mode,batch_rows,replay_rate,window=32,engine="stream"):
 """Prohibit silent engine/objective changes on a partially completed stream."""
 require_tx(db)
 if mode not in {"joint","semantic"}:raise ValueError("Invalid training mode")
 if type(batch_rows) is not int or not 1<=batch_rows<=16384:raise ValueError("Invalid batch_rows")
 if not isinstance(replay_rate,(int,float)) or not math.isfinite(replay_rate) or not 0<=replay_rate<=.25:raise ValueError("Replay rate must be in [0, .25]")
 policy=(mode,batch_rows,float(replay_rate))
 old=db.execute("SELECT mode,batch_rows,replay_rate FROM r6_run_modes WHERE stream=?",(stream,)).fetchone()
 if old is None:db.execute("INSERT INTO r6_run_modes VALUES(?,?,?,?)",(stream,*policy))
 elif old!=policy:raise ValueError("Training policy differs from committed stream; use the original mode, batch size and replay rate")
 geometry=(window,engine)
 if type(window) is not int or not 1<=window<=256 or engine not in {"stream","window","reference","auto"}:raise ValueError("Invalid training geometry")
 if mode=="joint":
  prior=db.execute("SELECT window,engine FROM r6_training_geometry WHERE stream=?",(stream,)).fetchone()
  if prior is None:db.execute("INSERT INTO r6_training_geometry VALUES(?,?,?)",(stream,*geometry))
  elif prior!=geometry:raise ValueError("Training window or requested engine differs from committed stream")
 return policy

def batch_stats(db,stream,start,end,rows,accepted,lexical,updates,tokens,targets,replayed,loss):
 require_tx(db)
 if loss is not None and (not math.isfinite(loss) or loss<0):raise ValueError("Nonfinite decoder loss")
 db.execute("INSERT INTO r6_batches VALUES(?,?,?,?,?,?,?,?,?,?,?)",(stream,start,end,rows,accepted,lexical,updates,tokens,targets,replayed,loss))
 metric(db,stream,"records",rows);metric(db,stream,"accepted",accepted)
 metric(db,stream,"lexical_tokens",lexical);metric(db,stream,"decoder_tokens",tokens)
 metric(db,stream,"decoder_target_tokens",targets);metric(db,stream,"decoder_updates",updates);metric(db,stream,"decoder_replay_records",replayed)
