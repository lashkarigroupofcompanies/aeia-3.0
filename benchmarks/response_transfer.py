"""Independent response shapes and held-out combinations of annotated cues."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from aria3 import fresh, with_model
from aria.query import Query
from benchmarks.learning_audit import inspect_answers, teach


def correction(root, seed, device, prior, expected):
    db=root/"answer.db"
    fresh(db,width=32,blocks=2,lr=.004,seed=seed)
    streams=[]
    prompt="What is the capital of Lorian?"
    teach(root,db,streams,[dict(question=prompt,answer=prior,semantic=False)]*4,
          "qa",device,0.)
    teach(root,db,streams,[dict(subject="Lorian",relation="capital",value=expected)],
          "fact",device,0.)
    def predict(m):
        return Query(m).answer(prompt,grounded=False,dialogue=True,max_tokens=8)["answer"]
    before=with_model(db,device,predict)
    z=teach(root,db,streams,[dict(question=prompt,expected=expected)],"feedback",device,0.)
    after=with_model(db,device,predict)
    return dict(prior=prior,expected=expected,before=before,after=after,
                exact=after==expected,lessons=z["validated_lessons"])


def emotion(root,seed,device):
    db=root/"annotation.db"
    fresh(db,width=32,blocks=2,lr=.004,seed=seed)
    cues=[("delighted","joy"),("thrilled","joy"),("worried","fear"),("afraid","fear")]
    frames=["I am {}","Today I feel {}","They are {}","You seem {}"]
    rows,seen,held=[],[],[]
    for i,frame in enumerate(frames):
        for j,(cue,label) in enumerate(cues):
            text=frame.format(cue)
            item=dict(question="emotion: "+text,answer=label)
            # Each cue and each frame occurs in training, but eight pairs do not.
            if (i+j)%2:
                held.append(item)
            else:
                seen.append(item)
                rows.append(dict(subject="speaker"+str(i),text=text,label=label,intensity=.85))
    stats=teach(root,db,[],rows*6,"emotion",device,0.)
    def assess(m):
        return dict(seen=inspect_answers(m,seen),held=inspect_answers(m,held))
    return dict(lessons=stats["validated_lessons"],**with_model(db,device,assess))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",default=[463,947,1873,2909])
    parser.add_argument("--devices",default="cpu")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    results=[]
    for seed in args.seeds:
        corrections=[]
        for old,new in (("River Bay","River"),("West","West Point"),
                        ("Lake of Ash","Lake of Gold"),("Black Hill","Blue Hill")):
            with TemporaryDirectory() as t:
                corrections.append(correction(Path(t),seed,args.devices,old,new))
        with TemporaryDirectory() as t:
            labels=emotion(Path(t),seed,args.devices)
        results.append(dict(seed=seed,corrections=corrections,emotion=labels))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(dict(devices=args.devices,torch=str(torch.__version__),runs=results),
                  f,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
