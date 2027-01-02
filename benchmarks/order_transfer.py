"""Order-sensitive relation-transfer control using entirely synthetic labels.

Each edge label occurs with BOTH head classes. Both directions of a pair
are held out together. There are no factual test outputs in the training DB.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import json
import random
import torch
from aria3 import fresh, with_model
from aria.reasoning.modern_objective import rank_path


def run(seed,devices):
    rng=random.Random(seed)
    labels=["edge"+str(i) for i in range(9)]
    rng.shuffle(labels)
    heads=["h0","h1"]
    train,held=[],[]
    # Three latent classes in a directed cycle. Each label appears equally
    # often in either position with either head, even on the held-out split.
    groups=[labels[i:i+3] for i in range(0,9,3)]
    for k,group in enumerate(groups):
        for i,left in enumerate(group):
            for j,right in enumerate(groups[(k+1)%3]):
                bucket=held if i==j else train
                bucket.extend([([left,right],"h0"),([right,left],"h1")])
    # Randomize presentation order so family lexicographic position gives no cue.
    rng.shuffle(train)
    rows=[]
    for n,(path,head) in enumerate(train):
        for j in range(2):
            t=f"example{n}item{j}"
            rows.append(dict(family=f"family{n}",premises=[
                [t+"x",path[0],t+"y"], [t+"y",path[1],t+"z"]],
                output=[t+"x",head,t+"z"]))
    def report(m):
        def measure(cases,use_graph):
            hits=0
            for path,truth in cases:
                z=rank_path(m,path,heads,use_graph=use_graph)
                if len(z["ranked"])==2:
                    (best,a),(_,b)=z["ranked"]
                    hits+=int(best==truth and a>b)
            return dict(correct=hits,total=len(cases))
        return dict(seen=measure(train,True),heldout=measure(held,True),neural_only=measure(held,False))
    with TemporaryDirectory() as folder:
        p=Path(folder)
        db=p/"order.db"
        fresh(db,width=32,blocks=2,seed=seed,lr=.004)
        # Keep all the accepted rules in one shared classification batch.
        from .learning_audit import write
        write(p/"rules",rows)
        (p/"manifest").write_text(json.dumps([dict(kind="rule_example",path="rules",trust=.95)]))
        from aria3 import train as fit
        stats=fit(db,p/"manifest",devices=devices,batch_rows=len(rows),replay_rate=0.)
        if stats["composition_targets"]!=len(train):
            raise RuntimeError("Not all families produced a composition target")
        return dict(seed=seed,training=stats,**with_model(db,devices,report))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",default=[3407,71,903,1819])
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    data=[run(seed,args.devices) for seed in args.seeds]
    with args.out.open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
