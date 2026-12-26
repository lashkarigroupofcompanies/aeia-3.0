"""Integration: actual DB/checkpoint, transactional trainer and CPU one-shot facts."""
import json,sqlite3,tempfile,unittest
from pathlib import Path
from contextlib import closing
from aria3 import fresh,migrate,train,readonly,digest
from aria.cognition import Engine,Graph
from aria.memory import Memory
from aria.learning import Learner
from aria.query import Query

class Integration(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory()
  self.root=Path(self.temp.name)
  self.db=self.root/"aria.db"
  fresh(self.db,width=32,blocks=2)
 def tearDown(self):self.temp.cleanup()
 def document(self,name,rows,kind,trust=.95):
  p=self.root/name
  p.write_text("".join((x if isinstance(x,str) else json.dumps(x))+"\n" for x in rows),encoding="utf-8")
  return {"path":name,"kind":kind,"trust":trust}
 def manifest(self,records):
  p=self.root/"manifest.json";p.write_text(json.dumps(records),encoding="utf-8");return p
 def test_semantic_resume_and_preserve(self):
  rec=self.document("facts.jsonl",[{"subject":"Mira","relation":"owns","value":"Telescope"},{"subject":"Mira","relation":"speaks","value":"Gujarati"}],"fact")
  mf=self.manifest([rec])
  with closing(readonly(self.db)) as db:old=db.execute("SELECT id,data FROM decoder ORDER BY id").fetchall()
  a=train(self.db,mf,semantic_only=True,limit_rows=1)
  self.assertTrue(a["paused"]);self.assertEqual(a["rows"],1)
  with closing(readonly(self.db)) as db:self.assertEqual(Engine(db).ask({"subject":"Mira","relation":"owns"})["answer"],"Telescope")
  b=train(self.db,mf,semantic_only=True)
  self.assertEqual(b["rows"],1);self.assertEqual(train(self.db,mf,semantic_only=True)["rows"],0)
  with closing(readonly(self.db)) as db:
   self.assertEqual(db.execute("SELECT count(*) FROM r6_assertions").fetchone()[0],2)
   self.assertEqual(old,db.execute("SELECT id,data FROM decoder ORDER BY id").fetchall())
   self.assertEqual(Engine(db).ask({"subject":"Mira","relation":"speaks"})["answer"],"Gujarati")
 def test_hybrid_and_query(self):
  rec=self.document("qa.jsonl",[{"question":"What is the capital of Norland?","answer":"Nova","subject":"Norland","relation":"capital"}],"qa")
  text=self.document("text.txt",["Nova is a city.","The city opens at dawn."],"text",.65)
  self.assertEqual(train(self.db,self.manifest([rec,text]),devices="cpu",batch_rows=1)["rows"],3)
  with closing(readonly(self.db)) as db:
   self.assertEqual(Engine(db).ask("What is the capital of Norland?")["answer"],"Nova")
   self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='r6_decoder'").fetchone())
  with closing(Memory(str(self.db))) as m:
   decoder=Learner(m)
   self.assertEqual(decoder.architecture,"graph_gru_v3")
   self.assertGreater(decoder.optimizer_steps,0)
   self.assertGreater(decoder.trained_targets,0)
   self.assertEqual(Query(decoder).answer("What is the capital of Norland?")["answer"],"Nova")
 def test_sentence(self):
  src=self.document("sentence.jsonl",[{"text":"The capital of Zorland is Vega."}],"sentence")
  train(self.db,self.manifest([src]),semantic_only=True)
  with closing(readonly(self.db)) as db:self.assertEqual(Engine(db).ask("What is the capital of Zorland?")["answer"],"Vega")
 def test_bad_record_rollback(self):
  src=self.document("bad.jsonl",[{"subject":"A","relation":"owns","value":"B"},{"subject":"A"}],"fact")
  with self.assertRaises(ValueError):train(self.db,self.manifest([src]),semantic_only=True,batch_rows=2)
  with closing(readonly(self.db)) as db:self.assertEqual(db.execute("SELECT count(*) FROM r6_assertions").fetchone()[0],0)
 def test_schedule_rejects_edited_source(self):
  src=self.document("facts.jsonl",[{"subject":"A","relation":"owns","value":"B"}],"fact")
  mf=self.manifest([src]);train(self.db,mf,semantic_only=True)
  self.document("facts.jsonl",[{"subject":"A","relation":"owns","value":"C"}],"fact")
  with self.assertRaises(ValueError):train(self.db,mf,semantic_only=True)
 def test_fresh_refuses_overwrite(self):
  before=digest(self.db)
  with self.assertRaises(ValueError):fresh(self.db)
  self.assertEqual(digest(self.db),before)
 def test_weighted_stream(self):
  doc=self.document("text.txt",["cat chases mouse. cat chases mouse."]*2,"text",.65)
  self.assertEqual(train(self.db,self.manifest([doc]),devices="cpu",weight_aware=True)["rows"],2)

if __name__=="__main__":unittest.main()
