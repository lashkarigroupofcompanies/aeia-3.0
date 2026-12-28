"""ARIA 3.0: single integrated graph-connected GRU with transactional reasoning.
No production DB is created until init. Legacy R5 source is available for historical
experiments, but a fresh ARIA3 DB uses one upgraded Learner and one decoder table.
"""
import argparse,hashlib,json,os,sqlite3,sys,tempfile,time,math,gc
from contextlib import closing
from pathlib import Path
from aria.cognition import initialize,enabled,Graph,Engine,ingest,consolidate,learning_queue
from aria.cognition.schema import metric,js
from aria.cognition.ingest import KINDS,record_kind
from aria.cognition.pipeline import replay_sample,retain_replay,replay_budget,bind_mode,batch_stats,lexical_tokens
from aria.memory import Memory
from aria.learning import Learner,tokenize,ASK,REPLY,END
from aria.query import Query

MAX_BATCH_BYTES=8*1024*1024
LANGUAGE_KINDS={"text","passage","qa","mixed"}
def digest(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def readonly(p):
 p=Path(p)
 if not p.is_file():raise ValueError("Database file does not exist: "+str(p))
 return sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True,timeout=30)
def fresh(path,blocks=3,*,width=64,history_limit=64,anchor_limit=24,lr=.001,seed=3407):
 import torch
 path=Path(path)
 if path.exists() or path.is_symlink():raise ValueError("Fresh database path already exists")
 if width<32 or blocks<1 or not math.isfinite(lr) or lr<=0:raise ValueError("Invalid decoder geometry or learning rate")
 path.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
  stage=Path(tmp)/"fresh.db"
  with closing(Memory(str(stage))) as m:
   with m.batch("maintenance:r6-init",0,1):
    initialize(m.frequency.guard)
    with torch.random.fork_rng(devices=[]):
     torch.manual_seed(seed)
     Learner(m,blocks=blocks,width=width,architecture="graph_gru_v3",lr=lr,history_limit=history_limit,anchor_limit=anchor_limit).save()
   integrity(m.frequency.guard)
  os.link(stage,path)
 return str(path)
def integrity(db):
 if db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:raise ValueError("SQLite integrity failure")
 if db.execute("PRAGMA foreign_key_check").fetchone():raise ValueError("Foreign key failure")
def migrate(source,path):
 source=Path(source);path=Path(path)
 if not source.is_file():raise ValueError("Missing source DB")
 if path.exists() or path.is_symlink() or path.resolve()==source.resolve():raise ValueError("Use fresh output file")
 path.parent.mkdir(parents=True,exist_ok=True)
 with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
  stage=Path(tmp)/"copy.db"
  with closing(readonly(source)) as src,closing(sqlite3.connect(stage)) as db:
   src.backup(db);integrity(db);db.execute("PRAGMA foreign_keys=ON")
   if enabled(db):raise ValueError("Already an ARIA3 DB")
   db.execute("BEGIN IMMEDIATE")
   try:
    initialize(db);g=Graph(db)
    # Legacy facts are imported with preserved provenance, NOT silently upgraded
    # to verified truth. Original R5 ledger and model remain fully queryable.
    has=db.execute("SELECT 1 FROM sqlite_master WHERE name='episodes'").fetchone()
    n=0
    if has:
     for row in db.execute("SELECT scope,subject,rel,label,negative,revision,excerpt,stream,byte,ordinal FROM episodes ORDER BY id"):
      scope,s,r,v,neg,rev,excerpt,stream,byte,ordinal=row
      n+=g.add(s,r,v,scope=scope,stream="legacy:"+stream,byte=byte,ordinal=ordinal,trust=.55,weight=.8,status="legacy",negative=bool(neg),excerpt=excerpt)
    db.commit()
   except BaseException:db.rollback();raise
   integrity(db)
   # Verify raw legacy tables, cursor rows and decoder blob before publication.
   for table in ("words","edges","relations","cursors","decoder"):
    if src.execute("SELECT count(*) FROM "+table).fetchone()!=db.execute("SELECT count(*) FROM "+table).fetchone():raise ValueError("Legacy table count changed: "+table)
   if src.execute("SELECT data FROM decoder WHERE id=1").fetchone()!=db.execute("SELECT data FROM decoder WHERE id=1").fetchone():raise ValueError("Legacy decoder changed")
   if src.execute("SELECT * FROM cursors ORDER BY stream").fetchall()!=db.execute("SELECT * FROM cursors ORDER BY stream").fetchall():raise ValueError("Legacy cursor changed")
  os.link(stage,path)
 return {"path":str(path),"legacy_assertions_imported":n,"legacy_status":"unverified; use legacy query or explicitly verified new evidence"}
def manifest(path):
 path=Path(path);doc=json.loads(path.read_text(encoding="utf-8-sig"))
 if not isinstance(doc,list) or not doc:raise ValueError("Manifest must contain nonempty record list")
 out=[];names=set();digests=set()
 from aria.cognition.graph import normalize,finite
 for x in doc:
  if not isinstance(x,dict) or set(x)-{"path","name","kind","scope","trust","source","split","language_mode"}:raise ValueError("Invalid manifest record")
  if x.get("split","train")!="train":raise ValueError("Validation/test datasets cannot enter training")
  f=(path.parent/x["path"]).resolve()
  if not f.is_file():raise ValueError("Missing dataset: "+str(f))
  k=x["kind"];n=x.get("name",f.name)
  if k not in KINDS or not isinstance(n,str) or not n or ":" in n or n in names:raise ValueError("Invalid or duplicate dataset name/type")
  names.add(n);stat=f.stat();h=digest(f);after=f.stat()
  if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError("Dataset changed during fingerprinting")
  scope=normalize(x.get("scope","global"));trust=finite(x.get("trust",.65))
  if (h,scope) in digests:raise ValueError("Duplicate dataset content in same scope")
  digests.add((h,scope));source=normalize(x.get("source","sha256:"+h));language=x.get("language_mode","auto")
  if language not in {"auto","joint","semantic"}:raise ValueError("Invalid stream language mode")
  if k not in LANGUAGE_KINDS and language not in {"auto","semantic"}:raise ValueError("Typed reasoning-only streams must be semantic")
  out.append((n,h,k,scope,trust,f,after.st_size,after.st_mtime_ns,source,language))
 return out
def bind_schedule(db,items):
 db.execute("BEGIN IMMEDIATE")
 try:
  initialize(db)
  old=db.execute("SELECT name,digest,kind,scope,trust FROM r6_streams ORDER BY position").fetchall()
  new=[x[:5] for x in items]
  if old!=new[:len(old)]:raise ValueError("Committed ARIA3 manifest prefix changed. Do not restart existing data.")
  for i,x in enumerate(items):
   policy=(x[8],x[9])
   if i>=len(old):
    db.execute("INSERT INTO r6_streams VALUES(?,?,?,?,?,?)",(i,*new[i]))
    db.execute("INSERT INTO r6_stream_sources VALUES(?,?,?)",(i,*policy))
   else:
    found=db.execute("SELECT source,language_mode FROM r6_stream_sources WHERE position=?",(i,)).fetchone()
    if found!=policy:raise ValueError("Source or language policy differs from registered manifest; old experiments require explicit conversion")
  db.commit()
 except BaseException:db.rollback();raise
def devices_for(s):
 import torch
 if s=="auto":
  n=torch.cuda.device_count();return ["cuda:0","cuda:1"][:min(2,n)] or ["cpu"]
 d=s.split(",")
 if not d or any(x!="cpu" and not(x.startswith("cuda:") and x[5:].isdigit() and int(x[5:])<torch.cuda.device_count()) for x in d):raise ValueError("Invalid or unavailable devices")
 if len(set(d))!=len(d) or ("cpu" in d and len(d)>1):raise ValueError("Invalid device selection")
 return d
def legacy_checkpoint(db):
 return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='decoder'").fetchone() and db.execute("SELECT 1 FROM decoder LIMIT 1").fetchone())
def read_batch(src,allowed):
 raw=[];total=0
 for _ in range(allowed):
  pos=src.tell();line=src.readline()
  if not line:break
  if raw and total+len(line)>MAX_BATCH_BYTES:
   src.seek(pos);break
  raw.append(line);total+=len(line)
 return raw,src.tell()
def language_record(effective,val):
 if effective=="text":return val
 if effective=="passage":
  if not isinstance(val.get("text"),str):raise ValueError("Passage requires text")
  return val["text"]
 if effective=="qa":
  q,a=val.get("question"),val.get("answer")
  if not isinstance(q,str) or not isinstance(a,str):raise ValueError("QA expects strings")
  return (q,a)
 return None

def train(path,manifest_path,*,semantic_only=False,engine="stream",devices="auto",batch_rows=512,limit_rows=None,weight_aware=None,threads=1,replay_rate=.10,window=32):
 path=Path(path)
 if not path.is_file():raise ValueError("Initialize the fresh database first")
 if type(batch_rows) is not int or not batch_rows>=1 or (limit_rows is not None and (type(limit_rows) is not int or limit_rows<1)):raise ValueError("Invalid row budget")
 if type(replay_rate) not in (int,float) or not math.isfinite(replay_rate) or not replay_rate>=0:raise ValueError("Replay ratio must be finite and nonnegative")
 if type(window) is not int or window<1:raise ValueError("Invalid training window")
 import torch
 torch.set_num_threads(max(1,threads))
 items=manifest(manifest_path)
 with closing(Memory(str(path))) as m:
  db=m.frequency.guard
  if not enabled(db):raise ValueError("Not an ARIA3 DB")
  if db.execute("SELECT 1 FROM sqlite_master WHERE name='r6_decoder'").fetchone():raise ValueError("Separate experimental Transformer checkpoint is not supported; create a fresh single-GRU DB")
  bind_schedule(db,items)
  model=None;device_list=None
  count=0;began=time.perf_counter();nt=0;lexical_total=0;accepted=0;replayed_total=0;updates_total=0
  def summary(paused):
   return dict(rows=count,tokens=nt,decoder_target_tokens=nt,decoder_updates=updates_total,lexical_tokens=lexical_total,replayed_records=replayed_total,accepted=accepted,seconds=time.perf_counter()-began,paused=paused)
  for i,(n,h,k,scope,trust,f,size,stamp,source,declared) in enumerate(items):
   stream=f"r6:{n}:{h}";pos=m.offset(stream)
   if not 0<=pos<=size:raise ValueError("Invalid resume cursor")
   if pos==size:continue
   mode="semantic" if k not in LANGUAGE_KINDS or semantic_only or declared=="semantic" else "joint"
   if semantic_only and declared=="joint":raise ValueError("Semantic-only conflicts with manifest joint mode")
   rate=float(replay_rate) if mode=="joint" else 0.
   if mode=="joint" and model is None:
    device_list=devices_for(devices);model=Learner(m,devices=device_list)
    if not model.modern:raise ValueError("Use a fresh graph_gru_v3 checkpoint for ARIA3 training")
    if weight_aware is not None:
     if model.optimizer_steps and model.r6_weighted!=weight_aware:raise ValueError("Weight-aware configuration differs from checkpoint")
     model.r6_weighted=weight_aware
    model.engine=engine
   with f.open("rb") as src:
    if 0<pos<size:
     src.seek(pos-1)
     if src.read(1)!=b"\n":raise ValueError("Resume not at line boundary")
    src.seek(pos)
    while pos<size:
     allowed=batch_rows if limit_rows is None else min(batch_rows,limit_rows-count)
     if allowed<=0:return summary(True)
     stat=f.stat()
     if (stat.st_size,stat.st_mtime_ns)!=(size,stamp):raise ValueError("Input changed during training")
     raw,end=read_batch(src,allowed)
     if not raw or end<=pos:raise ValueError("Unexpected EOF")
     current_window=window;retries=0
     while True:
      byte=pos;n_batch=t_batch=lex_batch=replay_count=updates=0;loss=None;records=[]
      try:
       with m.batch(stream,pos,end):
        bind_mode(db,stream,mode,batch_rows,rate,window,engine)
        from aria.cognition.adaptive import templates
        patterns=templates(db,scope) if k=="text" else None
        for line in raw:
         record=line.decode("utf-8-sig" if byte==0 else "utf-8").strip()
         if record:
          val=record if k=="text" else json.loads(record)
          effective=k if k=="text" else record_kind(val,k)
          n_batch+=ingest(db,val,kind=k,stream=stream,byte=byte,scope=scope,trust=trust,source_id=source,patterns=patterns)
          if mode=="joint":
           lang=language_record(effective,val)
           if lang is not None:records.append(lang)
         byte+=len(line)
        stat=f.stat()
        if byte!=end or (stat.st_size,stat.st_mtime_ns)!=(size,stamp):raise ValueError("Dataset changed")
        if mode=="joint" and records:
         steps=model.optimizer_steps;total_loss=0.
         prior=replay_sample(db,stream,pos,replay_budget(db,stream,len(records),rate));replay_count=len(prior)
         for lang in records:
          tokens=lexical_tokens(lang);lex_batch+=len(tokens)
          l,t=model.train_document(tokens,current_window,answer_only=not isinstance(lang,str))
          total_loss+=l;t_batch+=t
         # Replay rehearses only the same decoder, no duplicate graph observations.
         for lang in prior:
          l,t=model.train_document(lexical_tokens(lang),current_window,answer_only=not isinstance(lang,str),observe=False)
          total_loss+=l;t_batch+=t
         updates=model.optimizer_steps-steps;loss=total_loss/max(1,t_batch) if t_batch else None
         model.save()  # Vocabulary and weights must commit even if an all-prompt record has no targets.
         retain_replay(db,records,stream)
        batch_stats(db,stream,pos,end,len(raw),n_batch,lex_batch,updates,t_batch,t_batch,replay_count,loss)
        if mode=="joint":db.execute("INSERT INTO r6_batch_execution VALUES(?,?,?,?,?)",(stream,pos,model.engine,current_window,retries))
       break
      except torch.cuda.OutOfMemoryError:
       if mode!="joint" or model is None:raise
       retries+=1
       actual_engine=model.engine;weighted=model.r6_weighted
       if actual_engine=="stream":actual_engine="window"
       elif actual_engine in ("auto","window"):actual_engine="reference"
       elif current_window>1:current_window//=2
       else:raise
       model=None;gc.collect();torch.cuda.empty_cache()
       model=Learner(m,devices=device_list);model.engine=actual_engine;model.r6_weighted=weighted
       print("Rollback/retry",n,pos,actual_engine,current_window,flush=True)
     pos=end;count+=len(raw);nt+=t_batch;updates_total+=updates;replayed_total+=replay_count;lexical_total+=lex_batch;accepted+=n_batch
     loss_text=f" | train loss {loss:.4f}" if loss is not None else ""
     print(f"COMMITTED {i+1}/{len(items)} {n} {100*pos/max(1,size):.2f}% | {mode} | rows {count} | accepted {accepted} | targets {nt} | replay {replayed_total} | {count/max(.001,time.perf_counter()-began):.2f} rows/s"+loss_text,flush=True)
 return summary(False)
def heldout_guard(db,path):
 h=digest(path)
 if db.execute("SELECT 1 FROM r6_streams WHERE digest=?",(h,)).fetchone():raise ValueError("Identical content registered as training data; use genuinely held-out data")
 return h
def heldout_rows(path):
 with path.open("r",encoding="utf-8-sig") as f:
  for line in f:
   if line.strip():yield json.loads(line)
def eval_language(model,path,kind):
 import torch
 from torch.nn import functional as F
 heldout_guard(model.db,path);n=targets=oov=0;nll=0.
 with torch.inference_mode(),path.open("rb") as f:
  while True:
   raw,_=read_batch(f,128)
   if not raw:break
   for line in raw:
    text=line.decode("utf-8-sig").strip()
    if not text:continue
    r=language_record(kind,text if kind=="text" else json.loads(text));tokens=lexical_tokens(r)
    state=None;prev_logits=None;replying=isinstance(r,str)
    for token in tokens:
     i=model.memory.frequency.lookup(token)
     if prev_logits is not None and replying:
      nll+=float(F.cross_entropy(prev_logits[None],prev_logits.new_tensor([i or 0],dtype=torch.long),reduction="sum"))
      targets+=1;oov+=int(i is None)
     prev_logits,state,_,_=model.step(i or 0,state,token)
     if token==REPLY:replying=True
    n+=1
 loss=nll/targets if targets else None
 return dict(records=n,target_tokens=targets,oov_targets=oov,loss=loss,perplexity=math.exp(min(loss,700)) if loss is not None else None,method="heldout teacher-forced word prediction; OOV mapped to unknown",training_updates=0)
def with_model(path,devices,fn):
 if not path.is_file():raise ValueError("Database not initialized")
 with closing(Memory(str(path))) as m:
  db=m.frequency.guard
  db.execute("PRAGMA query_only=ON")
  # Decoder, vocabulary and graph must be from one committed read snapshot.
  db.execute("BEGIN")
  try:
   if not enabled(db):raise ValueError("Not an ARIA3 database; use the legacy R5 tool for ARIA 2.0")
   if db.execute("SELECT 1 FROM sqlite_master WHERE name='r6_decoder'").fetchone():raise ValueError("Separate experimental Transformer checkpoint is unsupported")
   if not legacy_checkpoint(db):raise ValueError("Single decoder checkpoint missing")
   model=Learner(m,devices=devices_for(devices))
   if not model.modern:raise ValueError("ARIA3 inference requires graph_gru_v3, not a migrated legacy decoder")
   model.eval()
   return fn(model)
  finally:db.rollback()
def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--db",type=Path,default=Path("db/aria_3_fresh.db"))
 sub=p.add_subparsers(dest="command",required=True)
 q=sub.add_parser("init");q.add_argument("--profile",choices=["tiny","compact","balanced","wide"],default="compact");q.add_argument("--blocks",type=int);q.add_argument("--width",type=int);q.add_argument("--history",type=int,default=64);q.add_argument("--anchors",type=int,default=24);q.add_argument("--lr",type=float,default=.001);q.add_argument("--seed",type=int,default=3407)
 q=sub.add_parser("train");q.add_argument("manifest",type=Path);q.add_argument("--semantic-only",action="store_true");q.add_argument("--engine",choices=["stream","window","reference","auto"],default="stream");q.add_argument("--devices",default="auto");q.add_argument("--batch-rows",type=int,default=512);q.add_argument("--limit-rows",type=int);q.add_argument("--threads",type=int,default=1);q.add_argument("--weight-aware",action="store_true",default=None);q.add_argument("--replay-rate",type=float,default=.10);q.add_argument("--window",type=int,default=32)
 q=sub.add_parser("ask");q.add_argument("question");q.add_argument("--scope",default="global");q.add_argument("--json",action="store_true");q.add_argument("--strict",action="store_true")
 q=sub.add_parser("generate",help="Same graph GRU, unverified neural language completion");q.add_argument("prompt");q.add_argument("--devices",default="cpu");q.add_argument("--max-tokens",type=int,default=64);q.add_argument("--question",action="store_true")
 q=sub.add_parser("decoder-info");q.add_argument("--devices",default="cpu")
 q=sub.add_parser("evaluate");q.add_argument("tests",type=Path);q.add_argument("--scope",default="global");q.add_argument("--items",action="store_true");q.add_argument("--out",type=Path)
 q=sub.add_parser("evaluate-language");q.add_argument("tests",type=Path);q.add_argument("--kind",choices=["text","qa","passage"],required=True);q.add_argument("--devices",default="cpu");q.add_argument("--out",type=Path)
 q=sub.add_parser("consolidate");q.add_argument("--scope",default="global")
 q=sub.add_parser("queue");q.add_argument("--scope",default="global")
 q=sub.add_parser("review");q.add_argument("--scope",default="global")
 sub.add_parser("audit")
 a=p.parse_args(argv);path=a.db
 if a.command=="init":
  width,depth={"tiny":(32,2),"compact":(64,3),"balanced":(128,4),"wide":(256,6)}[a.profile]
  z=fresh(path,a.blocks if a.blocks is not None else depth,width=a.width if a.width is not None else width,history_limit=a.history,anchor_limit=a.anchors,lr=a.lr,seed=a.seed)
 elif a.command=="train":z=train(path,a.manifest,semantic_only=a.semantic_only,engine=a.engine,devices=a.devices,batch_rows=a.batch_rows,limit_rows=a.limit_rows,weight_aware=a.weight_aware,threads=a.threads,replay_rate=a.replay_rate,window=a.window)
 elif a.command=="generate":z=with_model(path,a.devices,lambda m:dict(Query(m).answer(a.prompt,grounded=False,dialogue=a.question,max_tokens=a.max_tokens),verification="unverified_neural_generation",architecture=m.architecture))
 elif a.command=="decoder-info":z=with_model(path,a.devices,lambda m:m.info())
 elif a.command=="evaluate-language":z=with_model(path,a.devices,lambda m:eval_language(m,a.tests,a.kind))
 elif a.command=="consolidate":
  if not path.is_file():raise ValueError("Database not initialized")
  with closing(sqlite3.connect(path)) as db:
   db.execute("BEGIN IMMEDIATE");z=consolidate(db,a.scope);db.commit()
 else:
  with closing(readonly(path)) as db:
   db.execute("BEGIN")  # Stable graph snapshot during evaluation or inference.
   if not enabled(db):raise ValueError("Not an ARIA3 DB")
   if a.command=="ask":z=Engine(db).ask(json.loads(a.question) if a.json else a.question,a.scope,legacy=False,allow_observed=not a.strict)
   elif a.command=="evaluate":
    from aria.cognition.evaluate import evaluate
    heldout_guard(db,a.tests);z=evaluate(db,heldout_rows(a.tests),a.scope,include_items=a.items)
   elif a.command=="queue":z=learning_queue(db,a.scope)
   elif a.command=="review":
    from aria.cognition.review import conflicts
    z=conflicts(db,a.scope)
   elif a.command=="audit":
    integrity(db);z={x:db.execute('SELECT count(*) FROM "'+x+'"').fetchone()[0] for (x,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")};z["integrity"]="ok";z["decoder"]="single graph GRU checkpoint"
 if getattr(a,"out",None):
  with a.out.open("x",encoding="utf-8") as f:json.dump(z,f,indent=2,ensure_ascii=False,default=str)
 print(json.dumps(z,indent=2,ensure_ascii=False,default=str),flush=True)
if __name__=="__main__":main()
