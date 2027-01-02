"""Weight-aware lexical retrieval with exact final ordering and tie breaks."""
import heapq
import math
import numpy as np

_KINDS = ("sequence","inhibits","bridge")


def lexical_paths(memory, anchors, scores=None, *, budget=8, depth=2, weight_mix=.35):
    if not 0<=weight_mix<=1 or type(depth) is not int or depth<1 or type(budget) is not int or not 1<=budget<=128:
        raise ValueError("Invalid ranking budget")
    paths=[((int(n),),(),0.) for n in anchors]
    out,cache=[],{}
    if scores is not None:
        scores=np.asarray(scores)

    def candidates():
        for nodes,relations,score in paths:
            src=nodes[-1]
            if src not in cache:
                cache[src]=memory.weighted_edges(src)
            ids,kinds,weights=cache[src]
            indices=range(len(ids))
            if len(ids)>max(64,2*budget):
                # Local top-k is sufficient for global top-k. Keep all near ties,
                # then recompute the original scalar scores and tuple ordering.
                logs=np.log1p(np.abs(weights))
                values=weight_mix*(logs/(1+logs))
                if scores is not None:
                    values+=(1-weight_mix)*np.tanh(scores[ids].astype(np.float64))
                values[weights==0]=-np.inf
                for node in nodes:
                    values[ids==node]=-np.inf
                cut=np.partition(values,-budget)[-budget]
                indices=np.flatnonzero(values>=cut-1.e-12)
            for j in indices:
                dest,weight=int(ids[j]),float(weights[j])
                if dest in nodes or weight==0:
                    continue
                semantic=math.tanh(float(scores[dest])) if scores is not None else 0.
                log=math.log1p(abs(weight))
                step=(1-weight_mix)*semantic+weight_mix*(log/(1+log))
                yield score+step,nodes+(dest,),relations+(_KINDS[int(kinds[j])],)

    for _ in range(depth):
        best=heapq.nlargest(budget,candidates())
        paths=[(nodes,relations,score) for score,nodes,relations in best]
        out.extend((nodes,relations) for nodes,relations,_ in paths)
        if not paths:
            break
    return out
