import unittest
import torch
from torch import nn
from aria.reasoning.modern_objective import modern_fact_objective

class RankObjectiveTests(unittest.TestCase):
    def test_gradient_and_ranking_improvement(self):
        torch.manual_seed(41)
        class Vocab:
            def lookup(self, token):
                return {"alice":1,"bob":2,"located":3,"rome":4,"paris":5}.get(token)
        class Model:
            modern=True
            memory=type("Memory",(),{"frequency":Vocab()})()
            words=nn.Embedding(6,32)
            blocks=[type("Block",(),{"query":nn.Linear(32,32,bias=False)})()]
        model=Model()
        params=list(model.words.parameters())+list(model.blocks[0].query.parameters())
        opt=torch.optim.Adam(params,lr=.02)
        facts=[("alice","located","rome"),("bob","located","paris")]
        def score():
            with torch.no_grad():
                return float(modern_fact_objective(model,facts))
        before=score()
        for _ in range(60):
            opt.zero_grad()
            loss=modern_fact_objective(model,facts)
            loss.backward()
            opt.step()
        after=score()
        self.assertLess(after,before*.5)
        self.assertTrue(all(p.grad is not None for p in params))
    def test_duplicate_and_multi_value_pairs_not_false_negatives(self):
        class Vocab:
            def lookup(self, token):
                return {"alice":1,"bob":2,"located":3,"rome":4,"paris":5}.get(token)
        class Model:
            modern=True
            memory=type("Memory",(),{"frequency":Vocab()})()
            words=nn.Embedding(6,32)
            blocks=[type("Block",(),{"query":nn.Linear(32,32,bias=False)})()]
        m=Model()
        self.assertIsNone(modern_fact_objective(m,[("alice","located","rome")]*3))
        self.assertIsNone(modern_fact_objective(m,[("alice","located","rome"),("alice","located","paris")]))
        self.assertIsNotNone(modern_fact_objective(m,[("alice","located","rome"),("bob","located","paris")]))

    def test_requires_distinct_examples(self):
        class M: modern=False
        self.assertIsNone(modern_fact_objective(M(),[]))
if __name__=="__main__":unittest.main()
