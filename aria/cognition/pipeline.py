"""Integrated graph GRU: decoder-only replay and batch accounting.
All state changes run in the SAME Memory.batch transaction as the dataset cursor.
"""
import hashlib,json,math
from .schema import require_tx,js,metric

REPLAY_CAP=None  # Optional storage policy. By default retain every distinct record.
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
 Replay requests cannot draw more distinct items than are available.
 """
 require_tx(db)
 if type(count) is not int or count<0:raise ValueError("Invalid replay record count")
 if type(rate) not in (int,float) or not math.isfinite(rate) or rate<0:raise ValueError("Invalid replay rate")
 from fractions import Fraction
 ratio=Fraction(str(rate))
 old=db.execute("SELECT count FROM r6_metrics WHERE stream=? AND kind='decoder_eligible_records'",(stream,)).fetchone()
 previous=old[0] if old else 0
 eligible=previous+count
 metric(db,stream,"decoder_eligible_records",count)
 return int(eligible*ratio)-int(previous*ratio)

def _groups(db):
 # Connection-local counts: one initial index scan. Trigger changes roll back
 # in the same transaction as the reservoir. Refresh after external commits.
 ver=db.execute("PRAGMA data_version").fetchone()[0]
 db.execute("CREATE TEMP TABLE IF NOT EXISTS replay_sizes(source TEXT PRIMARY KEY,n INTEGER NOT NULL)")
 db.execute("CREATE TEMP TABLE IF NOT EXISTS replay_version(v INTEGER)")
 if db.execute("SELECT v FROM temp.replay_version").fetchone()!=(ver,):
  db.execute("DELETE FROM temp.replay_sizes")
  db.execute("INSERT INTO temp.replay_sizes SELECT source,count(*) FROM main.r6_replay GROUP BY source")
  db.execute("DELETE FROM temp.replay_version")
  db.execute("INSERT INTO temp.replay_version VALUES(?)",(ver,))
  db.execute("""CREATE TEMP TRIGGER IF NOT EXISTS replay_plus AFTER INSERT ON main.r6_replay BEGIN
   INSERT INTO replay_sizes VALUES(new.source,1) ON CONFLICT(source) DO UPDATE SET n=n+1;
  END""")
  db.execute("""CREATE TEMP TRIGGER IF NOT EXISTS replay_minus AFTER DELETE ON main.r6_replay BEGIN
   UPDATE replay_sizes SET n=n-1 WHERE source=old.source;
  END""")
 return db.execute("SELECT source,n FROM temp.replay_sizes WHERE n>0 ORDER BY source").fetchall()

def replay_sample(db,stream,offset,num):
 """Rehearse earlier sources fairly, reserving about 20% for current-stream history.
 Stable choices on the same committed DB and batch boundary.
 """
 require_tx(db);num=max(0,int(num))
 if not num:return []
 groups=_groups(db)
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
 """Keep distinct records. An optional cap uses per-source bottom hashes."""
 require_tx(db)
 for record in records:
  payload=js(record);raw=payload.encode("utf-8")
  key=hashlib.sha256(raw).hexdigest()
  db.execute("INSERT OR IGNORE INTO r6_replay(key,source,payload) VALUES(?,?,?)",(key,stream,payload))
 groups=_groups(db)
 n=sum(x[1] for x in groups)
 if REPLAY_CAP is None:return n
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
 if type(batch_rows) is not int or not batch_rows>=1:raise ValueError("Invalid batch_rows")
 if type(replay_rate) not in (int,float) or not math.isfinite(replay_rate) or not replay_rate>=0:raise ValueError("Replay ratio must be finite and nonnegative")
 policy=(mode,batch_rows,float(replay_rate))
 old=db.execute("SELECT mode,batch_rows,replay_rate FROM r6_run_modes WHERE stream=?",(stream,)).fetchone()
 if old is None:db.execute("INSERT INTO r6_run_modes VALUES(?,?,?,?)",(stream,*policy))
 elif old!=policy:raise ValueError("Training policy differs from committed stream; use the original mode, batch size and replay rate")
 geometry=(window,engine)
 if type(window) is not int or window<1 or engine not in {"stream","window","reference","auto"}:raise ValueError("Invalid training geometry")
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
