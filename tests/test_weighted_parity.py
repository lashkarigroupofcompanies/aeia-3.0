"""Compare dense cached retrieval to an exhaustive scalar reference."""
import heapq
import math
import unittest
from contextlib import closing
import numpy as np
from aria.memory import Memory
from aria.cognition.weighted import lexical_paths


def exhaustive(m, anchors, scores, depth, budget):
    paths=[((n,),(),0.) for n in anchors]
    result=[]
    for _ in range(depth):
        options=[]
        for path,rels,total in paths:
            lookup=dict(m.neighbours(path[-1]))
            for dest,kind in zip(*m.retrieval_edges(path[-1])):
                w=lookup.get(int(dest),1.) if kind<2 else 1.
                if dest in path or not w:
                    continue
                v=math.log1p(abs(w))
                x=.65*math.tanh(float(scores[dest]))+.35*(v/(1+v))
                options.append((total+x,path+(int(dest),),rels+(("sequence","inhibits","bridge")[kind],)))
        paths=[(a,b,c) for c,a,b in heapq.nlargest(budget,options)]
        result.extend((a,b) for a,b,c in paths)
    return result


class WeightedParity(unittest.TestCase):
    def test_mutations_ties_and_rollback(self):
        with closing(Memory(":memory:")) as m:
            with m.batch("a",0,1):
                ids=m.frequency.encode([str(i) for i in range(520)])
                m.add_edges((s,d,float(d%11-5)) for s in ids[:3] for d in ids[:480])
                m.link(1,3,"inhibits")
                m.link(2,4,"bridge")
                for i in range(5):
                    scores=np.random.default_rng(i).normal(size=521).astype("float32") if i else np.zeros(521)
                    for k in (1,8,32):
                        self.assertEqual(lexical_paths(m,ids[:3],scores,budget=k,depth=3),
                                         exhaustive(m,ids[:3],scores,3,k))
                    m.observe(1,3)
                    m.observe(2,501+i)
                    m.add_edges([(3,51,20.)])
                    self.assertEqual(m._cache_bytes,sum(e[2] for e in m._cache.values()))
            old=lexical_paths(m,[1],scores)
            with self.assertRaises(RuntimeError):
                with m.batch("a",1,2):
                    m.observe(1,9)
                    lexical_paths(m,[1],scores)
                    raise RuntimeError()
            self.assertEqual(lexical_paths(m,[1],scores),old)

    def test_deep_lexical_search_ends_on_cycle(self):
        with closing(Memory(":memory:")) as m:
            with m.batch("cycle",0,1):
                ids=m.frequency.encode([str(i) for i in range(33)])
                m.add_edges([(a,b,1.) for a,b in zip(ids,ids[1:]+ids[:1])])
                z=lexical_paths(m,ids[:1],depth=128)
                self.assertEqual(len(z),32)
                self.assertEqual(z[-1][0],tuple(ids))

    def test_small_adjacency_updates_existing_numeric_and_explicit_rows(self):
        with closing(Memory(":memory:")) as m:
            with m.batch("small",0,1):
                a,b,c=m.frequency.encode(["alpha","beta","gamma"])
                m.add_edges([(a,b,1.),(a,c,3.)])
                m.link(a,b,"inhibits")
                scores=np.zeros(4)
                for _ in range(6):
                    self.assertEqual(lexical_paths(m,[a],scores),exhaustive(m,[a],scores,2,8))
                    m.observe(a,b)
                    ids,kinds,weights=m.weighted_edges(a)
                    self.assertTrue(np.all(weights[ids==b]==dict(m.neighbours(a))[b]))
