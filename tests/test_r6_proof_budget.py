"""A bounded rule proof must not claim a winner from a partial search."""
import sqlite3
import unittest
from aria.cognition import initialize, Graph, Engine, RuleBank


class ProofBudget(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("BEGIN")
        initialize(self.db)
        self.addCleanup(self.db.close)
        self.graph = Graph(self.db)
        self.engine = Engine(self.db)
        self.bank = RuleBank(self.graph)
        self.graph.predicate("seat", cardinality="one")

    def teach(self, relation, value, position):
        self.graph.add("Nia", relation, value, stream="facts", byte=position)
        self.bank.explicit("demo" + str(position),
                           {"head": ["$0", "seat", "$1"],
                            "body": [["$0", relation, "$1"]]}, "test")

    def test_partial_competing_rules_abstain(self):
        self.teach("wants", "Red", 1)
        self.teach("reserves", "Blue", 2)
        q = {"subject": "Nia", "relation": "seat"}
        for budget in (4, 5, 6):
            with self.subTest(budget=budget):
                z = self.engine.ask(q, budget=budget)
                self.assertEqual(z["stop"], "budget")
                self.assertEqual(z["answer"], "")
        self.assertEqual(self.engine.ask(q, budget=128)["stop"], "ambiguous")

    def test_partial_exact_proof_also_abstains(self):
        self.teach("wants", "Red", 1)
        self.teach("reserves", "Blue", 2)
        q = {"prove": ["Nia", "seat", "Red"]}
        self.assertEqual(self.engine.ask(q, budget=4)["stop"], "budget")
        self.assertEqual(self.engine.ask(q, budget=128)["stop"], "ambiguous")

    def test_complete_single_rule_remains_supported(self):
        self.teach("wants", "Red", 1)
        z = self.engine.ask({"subject": "Nia", "relation": "seat"}, budget=128)
        self.assertEqual(z["stop"], "supported")
        self.assertEqual(z["answer"], "Red")
        self.assertEqual(self.engine.ask({"prove": ["Nia", "seat", "Red"]}, budget=128)["answer"], "yes")


if __name__ == "__main__":
    unittest.main()
