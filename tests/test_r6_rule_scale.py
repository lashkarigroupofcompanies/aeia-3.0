"""Regression controls for continual rule scaling and contradiction guards."""
import json,sqlite3,unittest
from aria.cognition import initialize,Graph
from aria.cognition.rules import RuleBank,Proof
from aria.cognition.schema import js

class RuleScaling(unittest.TestCase):
 def setUp(self):
  self.db=sqlite3.connect(":memory:");self.db.execute("PRAGMA foreign_keys=ON")
  self.addCleanup(self.db.close)
  self.db.execute("BEGIN");initialize(self.db)
  self.g=Graph(self.db);self.bank=RuleBank(self.g);self.n=0
 def ex(self,fam,pre,out,positive=True,stream="fixtures"):
  self.n+=1
  return self.bank.record(fam,{"premises":pre,"output":out},stream=stream,byte=self.n,positive=positive)
 def fact(self,s,r,o,**kw):
  self.n+=1
  return self.g.add(s,r,o,stream="facts",byte=self.n,**kw)
 def decl(self,family,head,body):
  self.bank.explicit(family,{"head":head,"body":body},"approved:test")
 def test_over_128_heldout_and_late_negative(self):
  for i in range(220):self.ex("inverse",[[f"A{i}","link",f"B{i}"]],[f"B{i}","back",f"A{i}"])
  self.assertEqual(self.db.execute("SELECT positives,negatives FROM r6_rule_families WHERE family='inverse'").fetchone(),(220,0))
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_examples WHERE family='inverse'").fetchone()[0],220)
  learned=self.bank.active("inverse");self.assertEqual(len(learned),1)
  self.assertEqual(self.db.execute("SELECT support,negative_hits FROM r6_rules WHERE id=?",(learned[0][0],)).fetchone(),(220,0))
  for i in range(30):
   s=f"holdout-a{i}";o=f"holdout-b{i}";self.fact(s,"link",o)
   self.assertTrue(any(t==(o,"back",s) for t,_,_ in Proof(self.g).solve("back",o,s)))
  self.ex("inverse",[["counter-a","link","counter-b"]],["counter-b","back","counter-a"],False)
  self.assertEqual(self.db.execute("SELECT positives,negatives FROM r6_rule_families WHERE family='inverse'").fetchone(),(220,1))
  self.assertEqual(self.db.execute("SELECT support,negative_hits,status FROM r6_rules WHERE id=?",(learned[0][0],)).fetchone(),(220,1,"rejected"))
  self.assertFalse(self.bank.active("inverse"))
  self.assertEqual(Proof(self.g).solve("back","holdout-b0","holdout-a0"),[])
 def test_duplicates_and_premise_order_not_counted_as_distinct(self):
  pre=[["A","l","B"],["B","l","C"]];out=["A","reach","C"]
  self.ex("route",pre,out)
  self.ex("route",list(reversed(pre)),out,stream="different-source")
  self.ex("route",pre+[pre[0]],out)
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_examples WHERE family='route'").fetchone()[0],3)
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_rule_unique_examples WHERE family='route'").fetchone()[0],1)
  self.assertFalse(self.bank.active("route"))
  self.ex("route",[["D","l","E"],["E","l","F"]],["D","reach","F"])
  self.assertEqual(len(self.bank.active("route")),1)
  before=self.db.execute("SELECT program,support,negative_hits,status FROM r6_rules WHERE family='route' ORDER BY program").fetchall()
  self.bank.fit("route","global")
  after=self.db.execute("SELECT program,support,negative_hits,status FROM r6_rules WHERE family='route' ORDER BY program").fetchall()
  self.assertEqual(before,after)
 def test_negative_before_first_positive(self):
  self.ex("inverse",[["X","link","Y"]],["Y","back","X"],False)
  self.ex("inverse",[["a","link","b"]],["b","back","a"])
  self.ex("inverse",[["c","link","d"]],["d","back","c"])
  self.assertEqual(self.bank.active("inverse"),[])
  self.assertEqual(self.db.execute("SELECT positives,negatives FROM r6_rule_families WHERE family='inverse'").fetchone(),(2,1))
 def test_manual_rule_revoke(self):
  h=["$1","back","$0"];body=[["$0","link","$1"]]
  self.decl("manual",h,body)
  self.assertTrue(self.bank.active("manual"))
  self.ex("manual",[["A","link","B"]],["B","back","A"],False)
  self.assertFalse(self.bank.active("manual"))
  self.assertEqual(self.db.execute("SELECT status,negative_hits FROM r6_rules WHERE family='manual' AND source='approved:test'").fetchone(),("rejected",1))
  self.decl("later",h,body)
  self.ex("late-decl",[["A","link","B"]],["B","back","A"],False)
  self.decl("late-decl",h,body)
  self.assertFalse(self.bank.active("late-decl"))
 def test_rule_per_head_not_global_top64(self):
  for i in range(96):
   self.decl(f"unrelated{i}",["$0",f"noise{i}","$1"],[["$0","link","$1"]])
  self.ex("needed",[["a","link","b"]],["b","back","a"])
  self.ex("needed",[["c","link","d"]],["d","back","c"])
  self.fact("unseen","link","partner")
  self.assertNotIn("back",[p["head"][1] for _,p,_ in self.bank.active()])
  out=Proof(self.g).solve("back","partner","unseen")
  self.assertTrue(out)
  self.assertEqual(out[0][0],("partner","back","unseen"))
  self.assertIn("rule",[x["type"] for x in out[0][2]])
 def test_verified_negative_blocks_intermediate_derivation(self):
  self.decl("q",["$0","q","$1"],[["$0","p","$1"]])
  self.decl("r",["$0","r","$1"],[["$0","q","$1"]])
  self.fact("node","p","target")
  self.assertTrue(Proof(self.g).solve("r","node","target"))
  self.fact("node","q","target",negative=True)
  self.assertEqual(Proof(self.g).solve("q","node","target"),[])
  self.assertEqual(Proof(self.g).solve("r","node","target"),[])
 def test_negative_typed_output(self):
  self.g.predicate("quantity",cardinality="many",range_type="number")
  self.decl("q",["$0","quantity","$1"],[["$0","p","$1"]])
  self.fact("node","p","42")
  self.assertTrue(Proof(self.g).solve("quantity","node","42"))
  self.fact("node","quantity",42,negative=True)
  self.assertEqual(Proof(self.g).solve("quantity","node","42"),[])
 def test_verified_single_value_blocks_alternative_and_nested_proof(self):
  self.g.predicate("seat",cardinality="one")
  self.decl("a",["$0","seat","$1"],[["$0","wants","$1"]])
  self.decl("b",["$0","approved","$1"],[["$0","seat","$1"]])
  self.fact("Nia","wants","Blue")
  self.fact("Nia","seat","Red")
  p=Proof(self.g)
  out=p.solve("seat","nia")
  self.assertEqual({t[2] for t,_,_ in out},{"red"})
  self.assertEqual(Proof(self.g).solve("approved","nia","blue"),[])
  self.assertTrue(Proof(self.g).solve("approved","nia","red"))
 def test_competing_derived_single_value_abstains(self):
  self.g.predicate("seat",cardinality="one")
  self.decl("a",["$0","seat","$1"],[["$0","wants","$1"]])
  self.fact("Nia","wants","Blue");self.fact("Nia","wants","Red")
  self.assertEqual(Proof(self.g).solve("seat","nia"),[])
  self.assertEqual(Proof(self.g).solve("seat","nia","blue"),[])
  self.assertEqual(Proof(self.g).solve("seat","nia","red"),[])
 def test_bootstrap_existing_ledger_and_fit_exact(self):
  # Simulate a pre-upgrade database where raw records predate derived counters.
  for i in range(4):
   p={"premises":[[f"x{i}","link",f"y{i}"]],"output":[f"y{i}","back",f"x{i}"]}
   self.db.execute("INSERT INTO r6_examples(family,scope,payload,positive,stream,byte,ordinal) VALUES('old','global',?,1,'old',?,0)",(js(p),i))
  self.ex("old",[["c","link","d"]],["d","back","c"])
  self.assertEqual(self.db.execute("SELECT positives,negatives FROM r6_rule_families WHERE family='old'").fetchone(),(5,0))
  self.assertEqual(len(self.bank.active("old")),1)
  self.assertEqual(self.db.execute("SELECT support FROM r6_rules WHERE family='old' AND status='accepted'").fetchone()[0],5)
 def test_transactions_and_identity(self):
  p={"premises":[["a","link","b"]],"output":["b","back","a"]}
  self.bank.record("id",p,stream="identity",byte=1)
  self.bank.record("id",p,stream="identity",byte=1)
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_examples").fetchone()[0],1)
  with self.assertRaises(ValueError):
   self.bank.record("id",p,stream="identity",byte=1,positive=False)
  self.db.commit();self.db.execute("BEGIN")
  self.ex("id",[["c","link","d"]],["d","back","c"])
  self.assertTrue(self.bank.active("id"))
  self.db.rollback()
  self.assertEqual(self.db.execute("SELECT positives,negatives FROM r6_rule_families WHERE family='id'").fetchone(),(1,0))
  self.assertFalse(self.bank.active("id"))
 def test_mode_cannot_mix(self):
  self.bank.record("math",{"inputs":[2,3],"output":5},stream="math",byte=1)
  with self.assertRaises(ValueError):self.ex("math",[["a","link","b"]],["b","back","a"])
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_examples WHERE family='math'").fetchone()[0],1)
 def test_proof_read_only(self):
  self.decl("hyp",["$0","yes","$1"],[["$0","if","$1"]])
  before=self.db.total_changes
  result=Proof(self.g,overlay=[["a","if","b"]]).solve("yes","a","b")
  self.assertTrue(result)
  self.assertEqual(before,self.db.total_changes)
  self.assertEqual(Proof(self.g).solve("yes","a","b"),[])
 def test_ground_example_validation(self):
  with self.assertRaises(ValueError):self.ex("bad",[["$0","link","b"]],["b","back","$0"])
  with self.assertRaises(ValueError):self.bank.record("bad",{"inputs":["x"*129],"output":"x"},stream="bad",byte=1)
  self.assertEqual(self.db.execute("SELECT count(*) FROM r6_examples").fetchone()[0],0)

if __name__=="__main__":unittest.main()
