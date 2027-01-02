"""Isolate the fact loss on a registered vocabulary in the actual trainer."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import torch
from aria3 import fresh, train, with_model
from aria.memory import Memory
from aria.learning import Learner
from aria.reasoning.modern_objective import rank_accuracy, register_labels
from .learning_audit import write


def run(root,seed,devices):
    db=root/"alignment.db"
    fresh(db,width=32,blocks=2,seed=seed,lr=.004)
    rng=random.Random(seed)
    values=[f"shade{i}" for i in range(8)]
    rng.shuffle(values)
    facts=[(f"item{i}","colour",v) for i,v in enumerate(values)]
    # Matching vocabulary and identical embeddings before the first loss.
    with closing(Memory(str(db))) as m:
        with m.batch("probe-register",0,1):
            model=Learner(m)
            register_labels(model,[t for row in facts for t in row])
            model.save()
    rows=[dict(subject=s,relation=p,value=v) for s,p,v in facts]
    write(root/"train.jsonl",rows*16)
    spec=root/"manifest.json"
    spec.write_text(json.dumps([dict(path="train.jsonl",kind="fact",trust=.95)]),encoding="utf8")
    def measure(m):
        return dict(steps=m.optimizer_steps,language_targets=m.trained_targets,
                    **rank_accuracy(m,facts))
    results=[with_model(db,devices,measure)]
    for n in [1,3,4,8]:
        stats=train(db,spec,devices=devices,batch_rows=8,limit_rows=8*n,replay_rate=0.)
        if stats["ranking_updates"]!=n or stats["decoder_target_tokens"] or stats["evidence_targets"]!=8*n:
            raise RuntimeError("Expected one pure fact update per group")
        results.append(with_model(db,devices,measure))
    return dict(seed=seed,measurements=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--devices",default="cpu")
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    runs=[]
    for seed in [3407,71,903,1819]:
        with TemporaryDirectory() as t:
            runs.append(run(Path(t),seed,args.devices))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(torch=str(torch.__version__),devices=args.devices,runs=runs),
                  f,indent=2,allow_nan=False)
