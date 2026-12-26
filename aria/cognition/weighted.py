"""Opt-in weight-aware lexical retrieval. R5's fast path remains the default.
Semantic assertions always use independent provenance/confidence in Graph.
"""
import math
import heapq
def lexical_paths(memory,anchors,scores=None,*,budget=8,depth=2,weight_mix=.35):
 if not 0<=weight_mix<=1 or not 1<=depth<=3 or not 1<=budget<=128:raise ValueError("Invalid ranking budget")
 paths=[((int(n),),(),0.) for n in anchors];out=[];cache={}
 kinds=("sequence","inhibits","bridge")
 def edges(n):
  if n not in cache:
   weights=dict(memory.neighbours(n));ids,types=memory.retrieval_edges(n)
   cache[n]=[(int(i),kinds[int(t)],float(weights.get(int(i),1.0)) if int(t)<2 else 1.0) for i,t in zip(ids,types)]
  return cache[n]
 for level in range(depth):
  def candidates():
   for nodes,relations,score in paths:
    for dest,kind,weight in edges(nodes[-1]):
     if dest in nodes or weight==0:continue
     semantic=math.tanh(float(scores[dest])) if scores is not None else 0.
     # Saturating weight magnitude avoids frequent-token domination. Negative
     # relations remain typed inhibits, not positive semantic evidence.
     strength=math.log1p(abs(weight))/(1+math.log1p(abs(weight)))
     step=(1-weight_mix)*semantic+weight_mix*strength
     yield (score+step,nodes+(dest,),relations+(kind,))
  best=heapq.nlargest(budget,candidates())
  paths=[(nodes,relations,score) for score,nodes,relations in best]
  out.extend((nodes,relations) for nodes,relations,_ in paths)
  if not paths:break
 return out
