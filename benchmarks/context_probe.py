"""Measure recall of the first cue after a variable number of filler tokens."""
import argparse
import json
from pathlib import Path
import random
import tempfile

import torch
from aria3 import fresh, with_model, eval_language
from .learning_audit import teach, write, inspect_answers


def probe(root,seed,heads,prompt_windows,devices):
    db=root/"qa.db"
    fresh(db,blocks=2,width=32,lr=.004,seed=seed,history_heads=heads)
    def row(cue,gap):
        return dict(question=cue+" "+" ".join(["wait"]*gap)+" label",
                    answer={"oak":"red","ash":"blue"}[cue],semantic=False)
    rows=[row(cue,gap) for gap in (20,22,24,26) for cue in ("oak","ash")]*4
    random.Random(seed).shuffle(rows)
    held=[row(cue,gap) for gap in (21,23,25,27) for cue in ("oak","ash")]
    heldfile=write(root/"held.jsonl",held)
    stats=teach(root,db,[],rows,"qa",devices,0.,window=4,prompt_windows=prompt_windows)
    def measure(model):
        return dict(generation=inspect_answers(model,held),loss=eval_language(model,heldfile,"qa"))
    return dict(seed=seed,heads=heads,prompt_windows=prompt_windows,training=stats,
                **with_model(db,devices,measure))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--devices",default="cpu")
    p.add_argument("--seeds",type=int,nargs="+",default=[3407,71,903,1819])
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    report=[]
    for seed in args.seeds:
        for heads,windows in [(1,4),(1,8),(4,8)]:
            with tempfile.TemporaryDirectory() as t:
                r=probe(Path(t),seed,heads,windows,args.devices)
                report.append(r)
                print(seed,heads,windows,r["generation"],r["loss"]["loss"],flush=True)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(torch=str(torch.__version__),devices=args.devices,runs=report),
                  f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
