"""Disposable CPU sanity check: does the sole GRU learn its supervised targets?
Exact repeated examples are NOT a generalization benchmark. No production DB is used.
"""
import argparse,json,sys,tempfile,time
from pathlib import Path
from contextlib import closing

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from aria3 import fresh,eval_language,with_model
from aria.learning import Learner
from aria.memory import Memory
from aria.cognition.pipeline import lexical_tokens
from aria.query import Query

def run(rounds=24):
 torch.set_num_threads(1)
 qa=[("What color is lantern one?","amber"),("What color is lantern two?","violet")]
 paraphrase=[("Which shade does lantern one have?","amber"),("Which shade does lantern two have?","violet")]
 with tempfile.TemporaryDirectory(prefix="aria3-gru-pilot-") as tmp:
  p=Path(tmp); db=p/"probe.db"; fresh(db,2,width=32,lr=.004,history_limit=16,anchor_limit=8)
  for name,rows in [("seen",qa),("unseen",paraphrase)]:
   (p/(name+".jsonl")).write_text("".join(json.dumps(dict(question=q,answer=a))+"\n" for q,a in rows),encoding="utf-8")
  def measure():
   def probe(m):
    return dict(seen=eval_language(m,p/"seen.jsonl","qa"),unseen=eval_language(m,p/"unseen.jsonl","qa"),
     exact_outputs=[Query(m).answer(q,grounded=False,dialogue=True,max_tokens=6)["answer"] for q,_ in qa],
     paraphrase_outputs=[Query(m).answer(q,grounded=False,dialogue=True,max_tokens=6)["answer"] for q,_ in paraphrase],
     model=m.info())
   return with_model(db,"cpu",probe)
  with closing(Memory(str(db))) as memory:
   m=Learner(memory,devices=["cpu"]);m.engine="stream"
   with memory.batch("pilot",0,1):
    for row in qa:m.train_document(lexical_tokens(row),32,answer_only=True)
    m.save()
   del m
  before=measure()
  with closing(Memory(str(db))) as memory:
   m=Learner(memory,devices=["cpu"]);m.engine="stream"
   began=time.perf_counter()
   with memory.batch("pilot",1,2):
    for _ in range(rounds):
     for row in qa:m.train_document(lexical_tokens(row),32,answer_only=True)
    m.save()
   elapsed=time.perf_counter()-began
   del m
  after=measure()
  return dict(method=f"2 synthetic QA pairs, initial 2 rows then {rounds*2} repeated rows; CPU width32 depth2, elapsed includes one checkpoint; no real-world benchmark",
   before=before,after=after,seconds=elapsed,rows_per_second=rounds*2/elapsed,
   exact_target_learning=after["seen"]["loss"]<before["seen"]["loss"],
   exact_matches_before=sum(o==a for o,(_,a) in zip(before["exact_outputs"],qa)),
   exact_matches_after=sum(o==a for o,(_,a) in zip(after["exact_outputs"],qa)))
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path);p.add_argument("--rounds",type=int,default=24);a=p.parse_args()
 result=run(a.rounds);s=json.dumps(result,indent=2);print(s)
 if a.out:
  with a.out.open("x",encoding="utf-8") as f:f.write(s+"\n")
