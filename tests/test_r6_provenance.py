"""Regression tests for independent sentence provenance and exact QA slot learning."""
import sqlite3
import unittest
from aria.cognition import initialize, Graph, Engine, ingest


class ProvenanceAndSlotLearning(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.addCleanup(self.db.close)
        self.db.execute("BEGIN")
        initialize(self.db)
        self.graph = Graph(self.db)
        self.engine = Engine(self.db)
        self.n = 0

    def record(self, kind, record, *, stream="trusted", source_id=None, trust=.95, scope="global"):
        self.n += 1
        return ingest(self.db, record, kind=kind, stream=stream, byte=self.n,
                      source_id=source_id, trust=trust, scope=scope)

    def teach(self, subject, answer, relation="colour", **kw):
        return self.record("qa", {"question": f"¿Qué tono muestra {subject}?",
                                  "answer": answer, "subject": subject,
                                  "relation": relation}, **kw)

    def test_sentence_uses_declared_source_across_streams(self):
        for stream in ("edition-one", "edition-two"):
            self.assertEqual(self.record("sentence", {"text": "The capital of Aster is Blue."},
                                        stream=stream, source_id="same-source", trust=.9), 1)
        self.assertEqual(self.record("sentence", {"text": "The capital of Aster is Red."},
                                    stream="rival-edition", source_id="rival-source", trust=.8), 1)
        self.assertEqual(self.db.execute("SELECT source FROM r6_assertions ORDER BY id").fetchall(),
                         [("same-source",), ("same-source",), ("rival-source",)])
        self.assertEqual(self.engine.ask({"subject": "Aster", "relation": "capital"})["stop"],
                         "ambiguous")

    def test_exact_multilingual_mask_teaches_new_entity_once(self):
        self.teach("Nia", "Red")
        self.teach("Mira", "Blue")
        self.assertIsNone(self.graph.locate("Jaya"))
        self.assertEqual(self.record("qa", {"question": "¿Qué tono muestra Jaya?", "answer": "Green"}), 1)
        self.assertEqual(self.engine.ask("¿Qué tono muestra Jaya?")["answer"], "Green")
        # Inferred QA observations cannot reinforce their own teaching mask.
        self.assertEqual(self.db.execute("SELECT count(DISTINCT subject) FROM r6_patterns").fetchone()[0], 2)
        self.assertEqual(self.db.execute("SELECT count FROM r6_metrics WHERE kind='exact_mask_qa'").fetchone()[0], 1)

    def test_exact_mask_does_not_ingest_low_trust(self):
        self.teach("Nia", "Red")
        self.teach("Mira", "Blue")
        self.assertEqual(self.record("qa", {"question": "¿Qué tono muestra Jaya?", "answer": "Green"},
                                    trust=.65), 0)
        self.assertIsNone(self.graph.locate("Jaya"))

    def test_two_supported_relations_for_same_mask_abstain(self):
        self.teach("Nia", "Red", "colour")
        self.teach("Mira", "Blue", "colour")
        self.teach("Vera", "Orange", "shade")
        self.teach("Lila", "Teal", "shade")
        self.assertEqual(self.record("qa", {"question": "¿Qué tono muestra Jaya?", "answer": "Green"}), 0)
        self.assertIsNone(self.graph.locate("Jaya"))
        self.assertEqual(self.db.execute("SELECT count FROM r6_metrics WHERE kind='ambiguous_qa_mask'").fetchone()[0], 1)

    def test_duplicate_teaching_subject_not_enough(self):
        self.teach("Nia", "Red", source_id="source-one")
        self.teach("Nia", "Red", stream="other", source_id="source-two")
        self.assertEqual(self.record("qa", {"question": "¿Qué tono muestra Jaya?", "answer": "Green"}), 0)
        self.assertIsNone(self.graph.locate("Jaya"))

    def test_slot_learning_respects_scope(self):
        self.teach("Nia", "Red")
        self.teach("Mira", "Blue")
        self.assertEqual(self.record("qa", {"question": "¿Qué tono muestra Jaya?", "answer": "Green"},
                                    scope="separate"), 0)
        self.assertIsNone(self.graph.locate("Jaya", "separate"))


if __name__ == "__main__":
    unittest.main()
