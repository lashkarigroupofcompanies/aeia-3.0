"""Synthetic, scope-isolated holdout tests for ARIA3 extended reasoning."""
import sqlite3
import random
import unittest
from fractions import Fraction

from aria.cognition import Engine, Graph, initialize, ingest
from aria.cognition.reasoning_ext import (
    exact_math, format_fraction, sequence_answer, record_sequence_example, token_spans,
)


class ExtendedReasoning(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.addCleanup(self.db.close)
        self.db.execute("BEGIN")
        initialize(self.db)
        self.g = Graph(self.db)
        self.e = Engine(self.db)
        self.i = 0

    def record(self, kind, data, scope="global", stream="test-verified", trust=.95):
        self.i += 1
        return ingest(self.db, data, kind=kind, stream=stream, byte=self.i, scope=scope, trust=trust)

    def fact(self, s, r, o, scope="global", **kw):
        return self.record("fact", dict(subject=s, relation=r, value=o, **kw), scope=scope)

    def seq_example(self, family, prefix, output, positive=True, scope="global"):
        self.i += 1
        return record_sequence_example(self.db, dict(family=family, prefix=prefix, next=output, positive=positive),
                                       stream="sequence-test", byte=self.i, scope=scope)

    def prove(self, s, r, o):
        return self.e.ask({"prove": [s, r, o]})

    def commonsense(self, s, r, o, scope="global"):
        return self.e.ask({"commonsense": {"subject": s, "relation": r, "value": o}}, scope)

    def test_long_paths_across_lengths_and_isolated_branches(self):
        for length in (4,8,12,16):
            scope='chain'+str(length)
            for i in range(length):
                self.fact('node'+str(i),'next_step','node'+str(i+1),scope=scope)
                self.fact('distractor'+str(i),'next_step','unused'+str(i),scope=scope)
            query={'subject':'node0','path':['next_step']*length,'depth':16}
            z=self.e.ask(query,scope=scope,budget=2048)
            self.assertEqual(z['stop'],'supported')
            self.assertIn('node'+str(length),z['answer'])
            missing=self.e.ask({'subject':'node0','path':['next_step']*(length+1),'depth':16},scope=scope,budget=2048)
            self.assertEqual(missing['stop'],'unknown')

    def test_eight_hop_graph_path_and_missing_link(self):
        for i in range(8):
            self.fact('node'+str(i),'next_step','node'+str(i+1))
        query={'subject':'node0','path':['next_step']*8,'depth':12}
        z=self.e.ask(query,budget=1024)
        self.assertEqual(z['stop'],'supported')
        self.assertIn('node8',z['answer'])
        self.assertEqual(self.e.ask({'subject':'node0','path':['next_step']*9,'depth':12},budget=1024)['stop'],'unknown')

    def test_multi_pass_deliberation_checks_evidence(self):
        from aria.cognition.deliberate import deliberate
        self.fact('alpha','linked_to','beta')
        supported=deliberate(self.db,{'subject':'alpha','path':['linked_to']},attempts=6,budget=96,depth=12)
        self.assertEqual(supported['stop'],'supported')
        self.assertTrue(supported['verified'])
        self.assertEqual(len(supported['deliberation']),6)
        missing=deliberate(self.db,{'subject':'unseen','path':['linked_to']},attempts=6,budget=96)
        self.assertFalse(missing['verified'])
        self.assertEqual(missing['stop'],'unknown')

    def test_emotion_annotation_is_provenance_aware(self):
        self.record('emotion', {'subject':'speaker one','label':'frustration','intensity':.7,'text':'The process is taking too long'})
        z=self.e.ask({'subject':'speaker one','path':['emotion_state']})
        self.assertEqual(z['stop'],'supported')
        self.assertIn('frustration',z['answer'])
        with self.assertRaises(ValueError):
            self.record('emotion',{'subject':'speaker two','label':'joy','intensity':1.5})

    def test_configurable_reasoning_depth_validation(self):
        self.fact('alpha', 'linked_to', 'beta')
        self.assertEqual(self.e.ask({'subject':'alpha','path':['linked_to'],'depth':12},budget=32)['stop'], 'supported')
        for depth in (-1, 33, 1.5, True):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                self.e.ask({'subject':'alpha','path':['linked_to'],'depth':depth},budget=32)

    def test_exact_arithmetic_precedence_and_parentheses(self):
        for expression, answer in [
            ("4 + 6 * 3", "22"), ("(4 + 6) * 3", "30"),
            ("-2^2", "-4"), ("(-2)^2", "4"), ("2^3^2", "512"),
            ("2^-3", "0.125"), ("2/3 + 3/7", "23/21"),
            ("1.2 - .75", "0.45"), ("17 // 5", "3"), ("17 % 5", "2"),
            ("3 * (8 - 3)", "15"), ("-(8-11)", "3"),
        ]:
            with self.subTest(expression=expression):
                self.assertEqual(exact_math(expression), answer)

    def test_exact_heldout_randomized(self):
        rng = random.Random(4081)
        for _ in range(80):
            a, b, c, d = rng.randrange(-200, 200), rng.randrange(-100, 100), rng.randrange(1, 100), rng.randrange(1, 50)
            expr = f"(({a}) + ({b})) * {c} / {d}"
            with self.subTest(expression=expr):
                self.assertEqual(self.e.ask({"calculate": expr})["answer"], format_fraction(Fraction((a+b)*c, d)))

    def test_arithmetic_natural_unicode_and_operator_words(self):
        self.assertEqual(self.e.ask("Calculate २ + ३ × ४?")["answer"], "14")
        self.assertEqual(self.e.ask("What is 18 divided by (2 plus 4)?")["answer"], "3")
        self.assertEqual(self.e.ask("Is 2^5 greater than 31?")["answer"], "true")
        self.assertEqual(self.e.ask({"calculate": "12 / 6 == 2"})["answer"], "true")
        self.assertIn("built-in", self.e.ask("3+4*5")["method"])

    def test_arithmetic_bounds_and_untrusted_text(self):
        for expr in ("6/0", "2^10000", "1+2 3", "2^(1/2)", "0^0", "9**33", "1<2<3", "999999999999999999999999999999999999999999999999999999999999"):
            with self.subTest(expression=expr):
                self.assertEqual(self.e.ask({"calculate": expr})["stop"], "unknown")
        self.assertEqual(self.e.ask("Calculate __import__('os')")["stop"], "unknown")

    def test_builtin_sequences_on_unseen_prefixes(self):
        examples = [
            ([6, 11, 16, 21], "26"), ([3, 9, 27, 81], "243"),
            ([1, 4, 9, 16, 25], "36"), ([1, 8, 27, 64, 125], "216"),
            ([3, 5, 8, 13, 21, 34], "55"), ([8, 6, 8, 6], "8"),
            ([4, 9, 11, 16, 18, 23], "25"),
        ]
        for xs, answer in examples:
            with self.subTest(prefix=xs):
                z = self.e.ask({"sequence": xs})
                self.assertEqual(z["answer"], answer)
                self.assertTrue(z["finite_hypothesis"])
        self.assertEqual(self.e.ask("Find the next term in the sequence: 2, 5, 8, 11, ?")["answer"], "14")

    def test_sequence_ambiguity_and_unknown(self):
        z = self.e.ask({"sequence": [3, 5, 8, 13, 21]})
        self.assertEqual(z["stop"], "ambiguous")  # cubic and sum-recurrence differ.
        self.assertEqual(set(z["candidates"]), {"33", "34"})
        self.assertEqual(self.e.ask({"sequence": [12, 2, 17, 6, 81, 41]})["stop"], "unknown")
        self.assertEqual(self.e.ask({"sequence": [1]})["stop"], "unknown")

    def test_sequence_induces_family_and_holdout(self):
        self.seq_example("jumps", [4, 10, 16, 22], 28)
        self.seq_example("jumps", [4, 10, 16, 22], 28)  # same prefix is not second support
        q = {"sequence": [1, 11, 21, 31], "family": "jumps"}
        self.assertEqual(self.e.ask(q)["stop"], "unknown")
        self.seq_example("jumps", [5, 9, 13, 17], 21)
        self.assertEqual(self.e.ask(q)["answer"], "41")
        self.assertEqual(self.e.ask(q)["method"], "learned sequence family")
        self.assertEqual(self.e.ask(q, "untrained-scope")["stop"], "unknown")
        self.assertEqual(self.e.ask({"sequence": [2, 4, 8, 16], "family": "jumps"})["stop"], "unknown")
        self.seq_example("jumps", [1, 11, 21, 31], 41, False)
        self.assertEqual(self.e.ask(q)["stop"], "unknown")

    def test_online_sequence_statistics_beyond_old_family_cap(self):
        for i in range(200):
            self.seq_example("continual", [i, i+7, i+14, i+21], i+28)
        for _ in range(5):
            self.seq_example("continual", [0, 7, 14, 21], 28)
        row = self.db.execute("SELECT positive_count,positive_prefixes FROM r6_sequence_stats WHERE family='continual'").fetchone()
        self.assertEqual(row, (200, 200))
        self.assertEqual(self.db.execute("SELECT count(*) FROM r6_sequence_examples WHERE family='continual'").fetchone()[0], 205)
        z = self.e.ask({"sequence":[10000,10009,10018,10027], "family":"continual"})
        self.assertEqual(z["answer"], "10036")
        self.seq_example("continual", [10000,10009,10018,10027], 10036, False)
        self.assertEqual(self.e.ask({"sequence":[10000,10009,10018,10027], "family":"continual"})["stop"], "unknown")

    def test_learned_family_disambiguates_builtin_hypotheses(self):
        # Two examples show the sum recurrence; the held-out prefix is
        # compatible with both cubic and sum but the learned family selects sum.
        self.seq_example("sum-chain", [2, 2, 4, 6, 10, 16], 26)
        self.seq_example("sum-chain", [4, 7, 11, 18, 29, 47], 76)
        q = {"sequence": [3, 5, 8, 13, 21], "family": "sum-chain"}
        self.assertEqual(self.e.ask(q)["answer"], "34")
        self.assertEqual(self.e.ask({"sequence": q["sequence"]})["stop"], "ambiguous")

    def test_open_world_logic_with_negative_and_unknown(self):
        self.fact("Cal", "sees", "moon")
        self.fact("Cal", "sees", "sun", negative=True)
        yes = {"atom": ["Cal", "sees", "moon"]}
        no = {"atom": ["Cal", "sees", "sun"]}
        absent = {"atom": ["Cal", "sees", "unknown"]}
        self.assertEqual(self.e.ask({"logic": {"not": no}})["answer"], "yes")
        self.assertEqual(self.e.ask({"logic": {"not": absent}})["stop"], "unknown")
        self.assertEqual(self.e.ask({"logic": {"and": [yes, absent]}})["stop"], "unknown")
        self.assertEqual(self.e.ask({"logic": {"or": [yes, absent]}})["answer"], "yes")
        self.assertEqual(self.e.ask({"logic": {"and": [no, absent]}})["answer"], "no")
        self.assertEqual(self.e.ask({"logic": {"and": [yes, {"compare": "(3*7)==21"}]}})["answer"], "yes")
        self.fact("Cal", "sees", "moon", negative=True)
        self.assertEqual(self.e.ask({"logic": yes})["stop"], "conflict")

    def test_conditional_learned_rule_on_unseen_hypotheses(self):
        for p, g, a in [("K1", "G1", "A1"), ("K2", "G2", "A2")]:
            self.record("rule_example", {"family": "allowance", "premises": [[p, "member_of", g], [g, "allows", a]], "output": [p, "permits", a]})
        q = {"conditional": {"given": [["K9", "member_of", "G9"], ["G9", "allows", "A9"]], "then": {"atom": ["K9", "permits", "A9"]}}}
        before = self.db.total_changes
        z = self.e.ask(q)
        self.assertEqual(z["answer"], "yes")
        self.assertTrue(z["hypothetical"])
        self.assertEqual(self.db.total_changes, before)
        self.assertEqual(self.prove("K9", "permits", "A9")["stop"], "unknown")
        self.fact("K9", "member_of", "G9", negative=True)
        self.assertEqual(self.e.ask(q)["stop"], "conflict")

    def test_commonsense_inheritance_override_and_scope(self):
        self.fact("Vehicle-X", "typically_can", "move")
        self.fact("Craft-X", "subclass_of", "Vehicle-X")
        self.fact("Naro", "is_a", "Craft-X")
        self.assertEqual(self.commonsense("Naro", "can", "move")["answer"], "yes")
        self.assertTrue(self.commonsense("Naro", "can", "move")["defeasible"])
        self.fact("Naro", "can", "move", negative=True)
        self.assertEqual(self.commonsense("Naro", "can", "move")["answer"], "no")
        self.assertEqual(self.commonsense("Naro", "can", "fly")["stop"], "unknown")
        self.assertEqual(self.commonsense("Naro", "can", "move", "other")["stop"], "unknown")
        self.fact("StillVehicle-X", "subclass_of", "Vehicle-X")
        self.fact("StillVehicle-X", "typically_can", "move", negative=True)
        self.fact("Nero", "is_a", "StillVehicle-X")
        self.assertEqual(self.commonsense("Nero", "can", "move")["answer"], "no")

    def test_commonsense_equal_depth_conflict(self):
        self.fact("Class-L", "typically_can", "roll")
        self.fact("Class-R", "typically_can", "roll", negative=True)
        self.fact("Unknown-Machine", "is_a", "Class-L")
        self.fact("Unknown-Machine", "is_a", "Class-R")
        self.assertEqual(self.commonsense("Unknown-Machine", "can", "roll")["stop"], "conflict")

    def test_multilingual_learned_span_transfer(self):
        cases = [
            ("¿De qué está hecho {}?", "Naro", "Mero", "Tero"),
            ("{} किस पदार्थ से बना है?", "तारा", "नाव", "दीप"),
            ("{}は何で作られていますか？", "赤石", "青石", "白石"),
            ("{}由什么制成？", "红星", "蓝星", "白星"),
            ("{}의 재료는 무엇입니까?", "노란돌", "파란돌", "붉은돌"),
        ]
        for i, (template, a, b, c) in enumerate(cases):
            scope = f"language-{i}"
            self.record("qa", {"question": template.format(a), "answer": "glass", "subject": a, "relation": "made_of"}, scope)
            self.record("qa", {"question": template.format(b), "answer": "metal", "subject": b, "relation": "made_of"}, scope)
            self.fact(c, "made_of", "wood", scope)
            with self.subTest(language=i):
                self.assertEqual(self.e.ask(template.format(c), scope)["answer"], "wood")
                self.assertEqual(self.e.ask(template.format(c), "otra-escena")["stop"], "unknown")

    def test_multilingual_requires_distinct_teaching_subjects(self):
        for n in range(4):
            self.record("qa", {"question": "甲石由什么制成？", "answer": "glass", "subject": "甲石", "relation": "made_of"}, stream=f"repeated-{n}")
        self.fact("乙石", "made_of", "metal")
        self.assertEqual(self.e.ask("乙石由什么制成？")["stop"], "unknown")
        self.assertEqual(self.e.ask("未知の質問です")["stop"], "unknown")

    def test_multilingual_combining_mark_preservation(self):
        _, tokens = token_spans("दीप किस पदार्थ से बना है?")
        self.assertIn("दीप", [x[0] for x in tokens])
        self.assertIn("किस", [x[0] for x in tokens])


if __name__ == "__main__":
    unittest.main()
