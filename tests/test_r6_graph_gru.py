"""Single-decoder regression tests: graph GRU quality, causal parity and persistence."""
import tempfile,shutil,unittest,sqlite3
from contextlib import closing
from pathlib import Path
import torch
from aria3 import fresh,readonly
from aria.learning import Learner,ASK,REPLY,END,tokenize
from aria.memory import Memory
from aria.query import Query
from aria.learning import checkpoint

class GraphGRU(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(1);self.t=tempfile.TemporaryDirectory();self.root=Path(self.t.name)
  self.db=self.root/"a.db";fresh(self.db,width=64,blocks=2,history_limit=4,anchor_limit=3,lr=.003)
 def tearDown(self):self.t.cleanup()
 def learner(self,path):return Memory(str(path))
 def test_single_checkpoint(self):
  with closing(self.learner(self.db)) as m:
   model=Learner(m)
   self.assertTrue(model.modern);self.assertEqual(model.width,64)
   self.assertTrue(hasattr(model.blocks[0],"context_gate"))
   self.assertTrue(hasattr(model,"spelling_project"))
   self.assertFalse(m.frequency.guard.execute("SELECT 1 FROM sqlite_master WHERE name='r6_decoder'").fetchone())
   self.assertTrue(m.frequency.guard.execute("SELECT data FROM decoder WHERE id=1").fetchone()[0].startswith(checkpoint.MAGIC))
 def test_answer_mask_and_replay(self):
  tokens=[ASK,*tokenize("What is the colour?"),REPLY,"blue",END]
  with closing(self.learner(self.db)) as m:
   model=Learner(m);model.engine="stream"
   with m.batch("qa",0,1):
    _,count=model.train_document(tokens,window=4,answer_only=True)
    model.save()
   self.assertEqual(count,2)
   edges=m.frequency.guard.execute("SELECT * FROM edges ORDER BY source,target").fetchall()
   words=m.frequency.guard.execute("SELECT * FROM words ORDER BY id").fetchall()
   steps=model.optimizer_steps
   with m.batch("qa",1,2):
    model.train_document(tokens,window=4,answer_only=True,observe=False);model.save()
   self.assertGreater(model.optimizer_steps,steps)
   self.assertEqual(edges,m.frequency.guard.execute("SELECT * FROM edges ORDER BY source,target").fetchall())
   self.assertEqual(words,m.frequency.guard.execute("SELECT * FROM words ORDER BY id").fetchall())
 def test_stream_reference_parity(self):
  alt=self.root/"reference.db";shutil.copy2(self.db,alt)
  seq=[*tokenize("Mira holds red keys. Mira never holds blue keys. नमस्ते"),END]
  outputs=[]
  for path,engine in [(self.db,"stream"),(alt,"reference")]:
   with closing(self.learner(path)) as m:
    model=Learner(m);model.engine=engine
    with m.batch("x",0,1):
     loss,count=model.train_document(seq,window=5);model.save()
    model.eval()
    with torch.no_grad():
     states=None
     for token in ["Mira","holds","red"]:
      logits,states,paths,_=model.step(m.frequency.lookup(token),states,token)
    outputs.append((loss,count,logits.detach().clone(),m.frequency.guard.execute("SELECT * FROM edges ORDER BY source,target").fetchall()))
  self.assertEqual(outputs[0][1],outputs[1][1]);self.assertEqual(outputs[0][3],outputs[1][3])
  self.assertAlmostEqual(outputs[0][0],outputs[1][0],places=3)
  torch.testing.assert_close(outputs[0][2],outputs[1][2],atol=1e-3,rtol=1e-3)
 def test_exact_committed_resume(self):
  alt=self.root/"restart.db";shutil.copy2(self.db,alt)
  seq=[[*tokenize("A demo lantern shines."),END],[*tokenize("A demo lantern glows."),END]]
  with closing(self.learner(self.db)) as m:
   model=Learner(m);model.engine="stream"
   for i,tokens in enumerate(seq):
    with m.batch("data",i,i+1):model.train_document(tokens,5);model.save()
   expected={k:v.detach().clone() for k,v in model.state_dict().items()};steps=model.optimizer_steps
  for i,tokens in enumerate(seq):
   with closing(self.learner(alt)) as m:
    model=Learner(m);model.engine="stream"
    with m.batch("data",i,i+1):model.train_document(tokens,5);model.save()
  with closing(self.learner(alt)) as m:
   model=Learner(m);self.assertEqual(model.optimizer_steps,steps)
   for k,v in model.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
 def test_context_bounds(self):
  with closing(self.learner(self.db)) as m:
   model=Learner(m);model.engine="stream"
   with m.batch("x",0,1):
    model.train_document([str(i) for i in range(12)]+[END],5);model.save()
   states=None
   with torch.no_grad():
    for i in range(12):
     _,states,_,_=model.step(m.frequency.lookup(str(i)),states,str(i))
   self.assertLessEqual(len(states[1]),3);self.assertLessEqual(len(states[2]),4)
 def test_embedding_growth_preserves_optimizer(self):
  with closing(self.learner(self.db)) as m:
   model=Learner(m);model.engine="stream"
   with m.batch("x",0,1):model.train_document(["x","y","z",END],4);model.save()
   old=model.words.weight;before=model.optimizer.state[old]["exp_avg"].clone()
   with m.batch("x",1,2):
    model.ensure_capacity(old.size(0)+1)
    after=model.optimizer.state[model.words.weight]["exp_avg"]
    torch.testing.assert_close(after[:old.size(0)],before,atol=0,rtol=0);model.save()
 def test_checkpoint_corruption(self):
  original=checkpoint.CHUNK_BYTES
  try:
   checkpoint.CHUNK_BYTES=2048
   with closing(self.learner(self.db)) as m:
    model=Learner(m)
    with m.batch("chunks",0,1):model.save()
    self.assertGreater(m.frequency.guard.execute("SELECT count(*) FROM decoder").fetchone()[0],2)
   with closing(self.learner(self.db)) as m:
    Learner(m)
    with m.batch("corrupt",0,1):m.frequency.guard.execute("UPDATE decoder SET data=? WHERE id=2",(b"corrupt",))
    with self.assertRaisesRegex(ValueError,"integrity"):Learner(m)
  finally:checkpoint.CHUNK_BYTES=original

if __name__=="__main__":unittest.main()
