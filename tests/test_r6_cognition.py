import sqlite3,unittest
from contextlib import closing
from aria.cognition import initialize,Graph,Engine,ingest,RuleBank
from aria.cognition.ingest import consolidate,learning_queue
from aria.cognition.weighted import lexical_paths
from aria.memory import Memory

class Cognitive(unittest.TestCase):
 def setUp(self):
  self.db=sqlite3.connect(":memory:");self.db.execute("PRAGMA foreign_keys=ON");self.addCleanup(self.db.close)
  self.db.execute("BEGIN");initialize(self.db);self.g=Graph(self.db);self.e=Engine(self.db);self.n=0
 def record(self,kind,record,scope="global",trust=.95,stream="verified"):
  self.n+=1
  return ingest(self.db,record,kind=kind,stream=stream,byte=self.n,scope=scope,trust=trust)
 def fact(self,s,r,o,**kw):
  scope=kw.pop("scope","global");stream=kw.pop("stream","verified")
  return self.record("fact",dict(subject=s,relation=r,value=o,**kw),scope=scope,stream=stream)
 def ask(self,s,r,**kw):return self.e.ask(dict(subject=s,relation=r,**kw))["answer"]
 def example(self,family,premises,out,positive=True):
  self.record("rule_example",dict(family=family,premises=premises,output=out,positive=positive))
 def test_new_qa_learns(self):
  self.record("qa",{"question":"What is the capital of Norvia?","answer":"Luma"})
  self.assertEqual(self.e.ask("What is the capital of Norvia?")["answer"],"Luma")
 def test_ambiguity_not_random(self):
  self.fact("Nia","lives_in","Pune");self.fact("Nia","lives_in","Delhi")
  self.assertEqual(self.e.ask({"subject":"Nia","relation":"lives_in"})["stop"],"ambiguous")
 def test_multivalued(self):
  self.fact("Paris","located_in","France");self.fact("Paris","located_in","Europe")
  self.assertEqual(set(self.ask("Paris","located_in").split("; ")),{"France","Europe"})
 def test_alias(self):
  self.record("alias",{"alias":"home","target":"house"})
  self.fact("Pantry","located_in","home");self.fact("Pantry","located_in","house")
  self.assertEqual(self.ask("Pantry","located_in"),"house")
 def test_late_alias(self):
  self.fact("Pantry","located_in","house");self.fact("Kitchen","located_in","home")
  self.record("alias",{"alias":"home","target":"house"})
  self.assertEqual(self.ask("Kitchen","located_in"),"house")
  self.fact("home","holds","Gold")
  self.assertEqual(self.ask("house","holds"),"Gold")
 def test_historical_version(self):
  self.fact("Nia","lives_in","Pune",version=1)
  self.fact("Nia","lives_in","Delhi",version=2)
  self.assertEqual(self.ask("Nia","lives_in",prior=True),"Pune")
 def test_explicit_negative(self):
  self.fact("Nia","holds","Gold",negative=True)
  self.assertEqual(self.e.ask({"subject":"Nia","relation":"holds","check":"Gold"})["answer"],"no")
  self.assertEqual(self.e.ask({"subject":"Nia","relation":"holds","check":"Silver"})["stop"],"unknown")
 def test_typed_registry(self):
  self.record("predicate",{"name":"mass","cardinality":"one","domain":"entity","range_type":"number"})
  self.record("node",{"kind":"entity","value":"Demo"})
  self.fact("Demo","mass",120)
  self.assertEqual(self.ask("Demo","mass"),"120")
  with self.assertRaises(ValueError):self.fact("Demo","mass","heavy")
 def test_sparse_semantic_coordinates(self):
  for s in ("Tree A","Tree B"):
   self.fact(s,"kind","tree");self.fact(s,"colour","green")
  self.fact("Car","kind","vehicle")
  z=self.e.ask({"similar_to":"Tree A"})
  self.assertEqual(z["neighbors"][0]["entity"],"Tree B")
  self.assertAlmostEqual(z["neighbors"][0]["similarity"],1)
 def test_scope(self):
  self.fact("balloon","holds","water",scope="case1");self.fact("balloon","holds","air",scope="case2")
  self.assertEqual(self.e.ask({"subject":"balloon","relation":"holds"},"case1")["answer"],"water")
  self.assertEqual(self.ask("balloon","holds"),"")
 def test_conflict(self):
  self.fact("Nia","holds","Gold");self.fact("Nia","holds","Gold",negative=True)
  self.assertEqual(self.e.ask({"subject":"Nia","relation":"holds"})["stop"],"conflict")
 def test_time(self):
  self.fact("Nia","lives_in","Pune",valid_from=1,valid_to=10)
  self.fact("Nia","lives_in","Delhi",valid_from=10)
  self.assertEqual(self.ask("Nia","lives_in",at=5),"Pune")
  self.assertEqual(self.ask("Nia","lives_in",at=12),"Delhi")
 def test_version(self):
  self.fact("Nia","lives_in","Pune",version=1)
  self.fact("Nia","lives_in","Delhi",version=2)
  self.assertEqual(self.ask("Nia","lives_in"),"Delhi")
 def test_qualified_scenarios(self):
  self.fact("Balloon","holds","Air",qualifiers={"scenario":"a"})
  self.fact("Balloon","holds","Water",qualifiers={"scenario":"b"})
  self.assertEqual(self.e.ask({"subject":"Balloon","relation":"holds"})["stop"],"ambiguous")
  self.assertEqual(self.ask("Balloon","holds",qualifiers={"scenario":"b"}),"Water")
 def test_observed_text_not_truth(self):
  self.record("text","Be open minded. Nia holds Gold.",trust=.65)
  self.assertEqual(self.ask("Be","opens"),"")
  self.assertEqual(self.ask("Nia","holds"),"")
 def test_independent_sources(self):
  for _ in range(10):self.fact("Aster","capital","Blue",weight=.6)
  self.fact("Aster","capital","Red",weight=.6,stream="other")
  self.assertEqual(self.e.ask({"subject":"Aster","relation":"capital"})["stop"],"ambiguous")
 def test_inverse_rule_on_unseen(self):
  self.example("inverse",[["a","zorp","b"]],["b","dax","a"])
  self.assertFalse(RuleBank(self.g).active("inverse"))
  self.example("inverse",[["c","zorp","d"]],["d","dax","c"])
  self.fact("E","zorp","F")
  self.assertEqual(self.ask("F","dax").casefold(),"e")
 def test_symmetry_on_unseen(self):
  self.example("sym",[["a","zorp","b"]],["b","zorp","a"])
  self.example("sym",[["c","zorp","d"]],["d","zorp","c"])
  self.fact("E","zorp","F")
  self.assertEqual(self.ask("F","zorp").casefold(),"e")
 def test_transitive_on_unseen(self):
  self.example("trans",[["a","zorp","b"],["b","zorp","c"]],["a","reach","c"])
  self.example("trans",[["d","zorp","e"],["e","zorp","f"]],["d","reach","f"])
  self.fact("G","zorp","H");self.fact("H","zorp","I")
  self.assertEqual(self.ask("G","reach").casefold(),"i")
 def test_negative_rejects(self):
  self.example("inv",[["a","zorp","b"]],["b","dax","a"])
  self.example("inv",[["c","zorp","d"]],["d","dax","c"])
  self.example("inv",[["e","zorp","f"]],["f","dax","e"],False)
  self.assertFalse(RuleBank(self.g).active("inv"))
 def test_operator_learning(self):
  for inputs,out in [([2,3],5),([7,4],11)]:
   self.record("rule_example",{"family":"twist","inputs":inputs,"output":out})
  self.assertEqual(self.e.ask({"operation":"twist","inputs":[13,29]})["answer"],"42")
  self.assertEqual(self.e.ask("What is 17 + 23?")["answer"],"40")
 def test_permute(self):
  for x,y in [("abc","cba"),("house","esuoh")]:self.record("rule_example",{"family":"flip","inputs":[x],"output":y})
  self.assertEqual(self.e.ask({"operation":"flip","inputs":["test"]})["answer"],"tset")
 def test_hypothesis(self):
  self.record("rule",{"family":"custom","program":{"head":["$0","dax","$1"],"body":[["$0","zorp","$1"]]}})
  before=self.db.total_changes
  self.assertEqual(self.e.ask({"subject":"A","relation":"dax","assume":[["A","zorp","B"]]})["answer"],"b")
  self.assertEqual(self.db.total_changes,before);self.assertEqual(self.ask("A","dax"),"")
 def test_plan_cycles(self):
  self.assertEqual(self.e.ask({"tasks":["C","A","B"],"dependencies":[["A","B"],["B","C"]]})["plan"],["A","B","C"])
  self.assertEqual(self.e.ask({"tasks":["A","B"],"dependencies":[["A","B"],["B","A"]]})["stop"],"conflict")
 def test_skill(self):
  self.record("skill",{"name":"make notes","steps":["Read source","Write notes"],"expected":["Notes"],"preconditions":["Source"]})
  self.record("skill_trial",{"name":"make notes","success":True,"observation":"Notes complete"})
  z=self.e.ask({"skill":"make notes"})
  self.assertTrue(z["requires_permission"]);self.assertEqual(z["confidence"],1)
 def test_rollback(self):
  self.db.commit();self.db.execute("BEGIN");self.fact("Q","r","V")
  self.db.rollback();self.assertEqual(self.ask("Q","r"),"")
 def test_rejected_untrusted_rule(self):
  with self.assertRaises(ValueError):self.record("rule",{"family":"bad","program":{}},trust=.4)
 def test_concept_consolidation_queue(self):
  for s in ("A","B"):
   self.fact(s,"r","Y");self.fact(s,"z","X")
  self.assertTrue(consolidate(self.db));self.assertTrue(learning_queue(self.db))
 def test_weight_magnitude(self):
  with closing(Memory(":memory:")) as m:
   with m.batch("x",0,1):
    a,b,c=m.frequency.encode(["a","b","c"]);m.add_edges([(a,b,1),(a,c,1000)])
    self.assertEqual(lexical_paths(m,[a],budget=1,depth=1)[0][0][-1],c)
    m.add_edges([(a,b,9999)])
    self.assertEqual(lexical_paths(m,[a],budget=1,depth=1)[0][0][-1],b)
 def test_pattern_learning(self):
  for s,o in [("Nia","Red"),("Mira","Blue"),("Jaya","Green")]:self.fact(s,"colour",o)
  for s,o in [("Nia","Red"),("Mira","Blue")]:self.record("qa",{"question":f"What shade can {s} display?","answer":o,"subject":s,"relation":"colour"})
  self.assertEqual(self.e.ask("What shade can Jaya display?")["answer"],"Green")
if __name__=="__main__":unittest.main()
