"""One graph-GRU checkpoint, transactionally chunked in the original decoder table."""
import hashlib,io,json,tempfile
import torch

MAGIC=b"ARIA3-GRAPH-GRU\n"
CHUNK_BYTES=8*1024*1024

def load(db):
 row=db.execute("SELECT data FROM decoder WHERE id=1").fetchone()
 if row is None:return {},None
 raw=bytes(row[0]);signature=hashlib.sha256(raw).hexdigest()
 if not raw.startswith(MAGIC):
  return torch.load(io.BytesIO(raw),weights_only=True,map_location="cpu"),signature
 meta=json.loads(raw[len(MAGIC):]);size=meta["size"];count=meta["chunks"]
 if type(size) is not int or size<1 or type(count) is not int or count<1:raise ValueError("Invalid decoder manifest")
 h=hashlib.sha256();seen=0;total=0
 with tempfile.SpooledTemporaryFile(max_size=CHUNK_BYTES) as f:
  for i,data in db.execute("SELECT id,data FROM decoder WHERE id>1 ORDER BY id"):
   if i!=seen+2 or not data:raise ValueError("Missing decoder checkpoint chunk")
   f.write(data);h.update(data);seen+=1;total+=len(data)
  if seen!=count or total!=size or h.hexdigest()!=meta["sha256"]:raise ValueError("Decoder checkpoint integrity failure")
  f.seek(0);return torch.load(f,weights_only=True,map_location="cpu"),signature

def save(db,payload,signature,*,modern=False):
 if not db.in_transaction:raise RuntimeError("Save inside Memory.batch")
 row=db.execute("SELECT data FROM decoder WHERE id=1").fetchone()
 current=hashlib.sha256(row[0]).hexdigest() if row else None
 if modern and current!=signature:raise RuntimeError("Stale decoder; reload committed checkpoint")
 if not modern:
  f=io.BytesIO();torch.save(payload,f);raw=f.getvalue()
  db.execute("INSERT OR REPLACE INTO decoder VALUES(1,?)",(raw,));return hashlib.sha256(raw).hexdigest()
 h=hashlib.sha256();size=0;chunk=0
 with tempfile.SpooledTemporaryFile(max_size=CHUNK_BYTES) as f:
  torch.save(payload,f);f.seek(0)
  while True:
   data=f.read(CHUNK_BYTES)
   if not data:break
   h.update(data);size+=len(data);chunk+=1
   db.execute("INSERT OR REPLACE INTO decoder VALUES(?,?)",(chunk+1,data))
  db.execute("DELETE FROM decoder WHERE id>?",(chunk+1,))
  raw=MAGIC+json.dumps({"size":size,"chunks":chunk,"sha256":h.hexdigest()},sort_keys=True).encode("utf8")
  db.execute("INSERT OR REPLACE INTO decoder VALUES(1,?)",(raw,))
  return hashlib.sha256(raw).hexdigest()
