"""The ARIA3 neural route rejects legacy checkpoints and uses one read snapshot."""
import tempfile,unittest
from pathlib import Path
from contextlib import closing
from aria3 import fresh,with_model
from aria.memory import Memory
from aria.learning import Learner

class InferenceGuard(unittest.TestCase):
 def test_legacy_checkpoint_rejected(self):
  with tempfile.TemporaryDirectory() as temp:
   db=Path(temp)/"legacy.db"
   with closing(Memory(str(db))) as m:
    with m.batch("init",0,1):Learner(m,blocks=2).save()
   with self.assertRaisesRegex(ValueError,"Not an ARIA3"):
    with_model(db,"cpu",lambda model:model.info())
 def test_single_modern_snapshot(self):
  with tempfile.TemporaryDirectory() as temp:
   db=Path(temp)/"fresh.db";fresh(db,2,width=32)
   def probe(m):
    self.assertTrue(m.db.in_transaction)
    self.assertEqual(m.db.execute("PRAGMA query_only").fetchone(),(1,))
    self.assertEqual(m.db.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE '%decoder%'").fetchall(),[("decoder",)])
    self.assertEqual(m.architecture,"graph_gru_v3")
    return m.info()
   self.assertEqual(with_model(db,"cpu",probe)["optimizer_steps"],0)
if __name__=="__main__":unittest.main()
