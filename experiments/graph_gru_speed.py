"""Matched tiny CPU core timing, not Kaggle GPU or full ingestion throughput."""
from pathlib import Path
import sys,tempfile,json,time,statistics
from contextlib import closing
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from aria.memory import Memory
from aria.learning import Learner,tokenize,END
from aria3 import fresh
def measure(mode,p):
 torch.manual_seed(3407)
 if mode=="v3":fresh(p,2,width=32)
 rows=[tokenize(x)+[END] for x in ("A lantern glows amber in the evening.","A violet flower grows near the window.","Water flows downhill into a lake.","The blue box holds four small beads.")]
 with closing(Memory(str(p))) as m:
  model=Learner(m,blocks=2,width=32,devices=["cpu"]);model.engine="stream"
  with m.batch("warm",0,1):
   for row in rows:model.train_document(row,32)
   model.save()
  n=tokens=0;begin=time.perf_counter()
  with m.batch("timed",0,1):
   for _ in range(12):
    for row in rows:
     _,t=model.train_document(row,32);n+=1;tokens+=t
   model.save()
  seconds=time.perf_counter()-begin
  return dict(mode=mode,parameters=model.info()["parameters"],rows=n,targets=tokens,seconds=seconds,rows_per_second=n/seconds)
def run():
 torch.set_num_threads(1);out=[]
 with tempfile.TemporaryDirectory(prefix="aria3-core-speed-") as tmp:
  for i in range(3):
   for mode in (("r5","v3") if i%2==0 else ("v3","r5")):
    out.append(measure(mode,Path(tmp)/f"{i}-{mode}.db"))
 med={m:statistics.median(x["rows_per_second"] for x in out if x["mode"]==m) for m in ("r5","v3")}
 return dict(method="CPU, width32 depth2 both, 48 text rows per timed run, 3 warmed trials per mode, same lexical corpus, model training + checkpoint only; different neural parameter counts and optimizers; not full R5/R6 ingestion or GPU performance",trials=out,median_rows_per_second=med,relative_v3_to_r5=med["v3"]/med["r5"])
if __name__=="__main__":
 result=run();s=json.dumps(result,indent=2);print(s)
 if len(sys.argv)>1:
  with Path(sys.argv[1]).open("x",encoding="utf-8") as f:f.write(s+"\n")
