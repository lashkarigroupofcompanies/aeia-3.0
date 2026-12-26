"""Continual-learning regressions: replay fairness, credits, policy, and integration."""
import json,sqlite3,tempfile,unittest
from pathlib import Path
from contextlib import closing
from unittest.mock import patch
from aria.cognition.schema import initialize
from aria.cognition import pipeline
from aria3 import fresh,train,with_model

class ReplayPolicy(unittest.TestCase):
 def setUp(self):
  self.db=sqlite3.connect(":memory:")
  self.db.execute("BEGIN");initialize(self.db);self.db.commit()
 def tearDown(self):self.db.close()
 def test_fractional_replay_commits_and_rollback(self):
  for _ in range(9):
   with self.db:self.db.execute("BEGIN");self.assertEqual(pipeline.replay_budget(self.db,"stream",1,.1),0)
  self.db.execute("BEGIN");self.assertEqual(pipeline.replay_budget(self.db,"stream",1,.1),1);self.db.rollback()
  self.db.execute("BEGIN");self.assertEqual(pipeline.replay_budget(self.db,"stream",1,.1),1);self.db.commit()
  self.db.execute("BEGIN");self.assertEqual(pipeline.replay_budget(self.db,"disabled",100,0),0);self.db.commit()
 def test_rate_independent_of_small_batch_partition(self):
  self.db.execute("BEGIN")
  whole=pipeline.replay_budget(self.db,"whole",40,.1)
  split=sum(pipeline.replay_budget(self.db,"split",1,.1) for _ in range(40))
  self.assertEqual(whole,4);self.assertEqual(whole,split);self.db.commit()
 def test_rare_stream_preserved_and_balanced(self):
  self.db.execute("BEGIN")
  with patch.object(pipeline,"REPLAY_CAP",12):
   pipeline.retain_replay(self.db,["rare-a","rare-b","rare-c"],"rare")
   pipeline.retain_replay(self.db,[f"large-{i}" for i in range(100)],"large")
   pipeline.retain_replay(self.db,[f"third-{i}" for i in range(20)],"third")
   counts=dict(self.db.execute("SELECT source,count(*) FROM r6_replay GROUP BY source"))
   self.assertEqual(counts["rare"],3);self.assertEqual(sum(counts.values()),12)
   self.assertLessEqual(abs(counts["large"]-counts["third"]),1)
   a=pipeline.replay_sample(self.db,"new",123,6)
   self.assertEqual(a,pipeline.replay_sample(self.db,"new",123,6))
   self.assertEqual(len(set(a)),6)
   self.assertEqual(sum(x.startswith("rare") for x in a),2)
   self.assertEqual(sum(x.startswith("large") for x in a),2)
   self.assertEqual(sum(x.startswith("third") for x in a),2)
   # Include current-stream past observations when earlier streams also exist.
   self.assertTrue(any(x.startswith("third") for x in pipeline.replay_sample(self.db,"third",0,10)))
   self.assertEqual(pipeline.retain_replay(self.db,["rare-a"]*4,"rare"),12)
  self.db.commit()
 def test_geometry_never_silently_switches(self):
  self.db.execute("BEGIN")
  pipeline.bind_mode(self.db,"s","joint",512,.1,32,"stream");self.db.commit()
  self.db.execute("BEGIN")
  with self.assertRaisesRegex(ValueError,"window or requested engine"):
   pipeline.bind_mode(self.db,"s","joint",512,.1,64,"stream")
  self.db.rollback()
  self.db.execute("BEGIN")
  with self.assertRaisesRegex(ValueError,"window or requested engine"):
   pipeline.bind_mode(self.db,"s","joint",512,.1,32,"reference")
  self.db.rollback()
 def test_one_row_training_resumes_with_replay(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);db=p/"test.db";fresh(db,2,width=32,history_limit=16,anchor_limit=8)
   (p/"text.txt").write_text("".join(f"A small lantern number {i} glows.\n" for i in range(11)),encoding="utf-8")
   (p/"manifest.json").write_text(json.dumps([dict(path="text.txt",kind="text",name="one-row")]),encoding="utf-8")
   kwargs=dict(devices="cpu",batch_rows=1,replay_rate=.1,window=16)
   self.assertEqual(train(db,p/"manifest.json",limit_rows=9,**kwargs)["replayed_records"],0)
   with self.assertRaisesRegex(ValueError,"window or requested engine"):
    train(db,p/"manifest.json",limit_rows=1,**dict(kwargs,window=32))
   z=train(db,p/"manifest.json",**kwargs)
   self.assertEqual(z["replayed_records"],1)
   with closing(sqlite3.connect(db)) as conn:
    self.assertEqual(conn.execute("SELECT sum(replay_records) FROM r6_batches").fetchone()[0],1)
    self.assertEqual(conn.execute("SELECT count FROM r6_metrics WHERE kind='decoder_eligible_records'").fetchone()[0],11)
    self.assertEqual(conn.execute("SELECT count(*) FROM r6_batch_execution").fetchone()[0],11)
   self.assertEqual(with_model(db,"cpu",lambda m:m.architecture),"graph_gru_v3")
if __name__=="__main__":unittest.main()
