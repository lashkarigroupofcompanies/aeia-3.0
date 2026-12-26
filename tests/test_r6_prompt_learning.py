"""QA supervision reaches a bounded number of earlier prompt positions."""
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import torch

from aria3 import fresh
from aria.learning import Learner, ASK, REPLY, END
from aria.memory import Memory


class PromptLearning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def registered_db(self, name, tokens):
        path = self.root / name
        fresh(path, width=32, blocks=2, history_limit=4, anchor_limit=3, lr=.003)
        # Register the vocabulary before training to isolate truncated-BPTT
        # behavior from the independently necessary embedding-growth flush.
        with closing(Memory(str(path))) as memory:
            with memory.batch("registry", 0, 1):
                memory.frequency.encode(tokens)
        return path

    def train_with_input_probe(self, path, tokens, engine, watched, answer_only=True):
        with closing(Memory(str(path))) as memory:
            model = Learner(memory)
            model.engine = engine
            watched_ids = {memory.frequency.lookup(t): t for t in watched}
            captured = {}
            source_input = model._source_input

            # A tied embedding's weight gradient alone does NOT prove prompt
            # learning: every vocabulary row can receive output-softmax
            # gradient. Probe the actual contextual input tensor instead.
            def capture(source, surface, batch):
                word = source_input(source, surface, batch)
                if source in watched_ids:
                    word.retain_grad()
                    captured[watched_ids[source]] = word
                return word

            model._source_input = capture
            with memory.batch("train", 0, 1):
                loss, count = model.train_document(iter(tokens), 4, answer_only=answer_only)
                model.save()
            gradients = {
                token: 0. if tensor.grad is None else float(tensor.grad.norm())
                for token, tensor in captured.items()
            }
            # Probe deterministic inference after training without the hook.
            model._source_input = source_input
            model.eval()
            with torch.no_grad():
                states = None
                for token in tokens[:min(7, len(tokens))]:
                    logits, states, _, _ = model.step(memory.frequency.lookup(token), states, token)
            return (loss, count, model.optimizer_steps, gradients, logits.detach().clone())

    def test_answer_gradient_reaches_early_prompt_and_engine_parity(self):
        tokens = [ASK, "important", "subject", "has", "a", "unique", "color", "today",
                  REPLY, "violet", END]
        first = self.registered_db("reference.db", tokens)
        outcomes = []
        for engine in ("reference", "stream", "window"):
            path = first if engine == "reference" else self.root / (engine + ".db")
            if engine != "reference":
                shutil.copy2(self.root / "initial.db", path)
            else:
                shutil.copy2(first, self.root / "initial.db")
            results = self.train_with_input_probe(path, tokens, engine, ["important"])
            self.assertEqual(results[1], 2, engine)
            self.assertEqual(results[2], 2, engine)
            self.assertGreater(results[3]["important"], 1e-10, engine)
            outcomes.append(results)
        for result in outcomes[1:]:
            self.assertAlmostEqual(result[0], outcomes[0][0], places=3)
            torch.testing.assert_close(result[4], outcomes[0][4], rtol=1e-3, atol=1e-3)

    def test_long_prompt_remains_bounded(self):
        tokens = [ASK, *("p" + str(i) for i in range(28)), REPLY, "blue", END]
        path = self.registered_db("long.db", tokens)
        loss, count, steps, gradients, _ = self.train_with_input_probe(
            path, tokens, "stream", ["p0", "p20"])
        self.assertEqual(count, 2)
        self.assertEqual(steps, 2)
        self.assertEqual(gradients["p0"], 0.)
        self.assertGreater(gradients["p20"], 1e-10)

    def test_text_and_short_qa_keep_ordinary_windows(self):
        text = [*("t" + str(i) for i in range(12)), END]
        path = self.registered_db("text.db", text)
        _, count, steps, _, _ = self.train_with_input_probe(
            path, text, "stream", [], answer_only=False)
        self.assertEqual((count, steps), (12, 3))
        qa = [ASK, "question", REPLY, "answer", END]
        path = self.registered_db("short.db", qa)
        _, count, steps, _, _ = self.train_with_input_probe(path, qa, "stream", [])
        self.assertEqual((count, steps), (2, 1))


if __name__ == "__main__":
    unittest.main()
