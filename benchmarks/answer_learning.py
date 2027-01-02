"""Test first exposure, later-word correction and unseen prompt variants."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from aria3 import fresh, with_model, eval_language
from aria.learning import ASK, REPLY, tokenize
from aria.query import Query
from benchmarks.learning_audit import inspect_answers, teach, write


@torch.inference_mode()
def contrast(model,question,prefix,truth,old):
    lookup=model.memory.frequency.lookup
    state=None
    for token in [ASK,*tokenize(question),REPLY,*tokenize(prefix)]:
        logits,state,_,_=model.step(lookup(token) or 0,state,token)
    z=Query(model).answer(question,dialogue=True,grounded=False,max_tokens=6)
    return dict(margin=float(logits[lookup(truth)]-logits[lookup(old)]),
                answer=z["answer"],stop=z["stop"])


def later_word(root,seed,devices):
    path=root/"correction.db"
    fresh(path,width=32,blocks=2,lr=.004,seed=seed)
    q="What is the capital of Northland?"
    streams=[]
    teach(root,path,streams,[dict(question=q,answer="New Vale",semantic=False)]*4,"qa",devices,0.)
    teach(root,path,streams,[dict(subject="Northland",relation="capital",value="New Port")],
          "fact",devices,0.)
    def measure(model):
        return contrast(model,q,"New","Port","Vale")
    before=with_model(path,devices,measure)
    z=teach(root,path,streams,[dict(question=q,expected="New Port")],"feedback",devices,0.)
    after=with_model(path,devices,measure)
    return dict(seed=seed,before=before,after=after,lessons=z["validated_lessons"])


def instruction(root,seed,devices):
    path=root/"instruction.db"
    fresh(path,width=32,blocks=2,lr=.004,seed=seed)
    pairs=[("oak","red"),("ash","blue"),("elm","green"),("fir","pink")]
    rows=[dict(question="label "+x,answer=y) for x,y in pairs]
    held=[dict(question="please label "+x,answer=y) for x,y in pairs]
    test_file=write(root/"test.jsonl",held)
    streams=[]
    def measure(model):
        return dict(seen=inspect_answers(model,rows),variant=inspect_answers(model,held),
                    heldout_loss=eval_language(model,test_file,"qa")["loss"])
    trials=[]
    for count in [1,3,4]:
        stats=teach(root,path,streams,rows*count,"instruction",devices,0.)
        trials.append(dict(targets=stats["decoder_target_tokens"],**with_model(path,devices,measure)))
    return dict(seed=seed,trials=trials)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[3407,71,903,1819,2579,8221,4073,9901])
    p.add_argument("--devices",default="cpu")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    results=dict(devices=args.devices,torch=str(torch.__version__),later_word=[],instruction=[])
    for seed in args.seeds:
        for test in (later_word,instruction):
            with TemporaryDirectory() as tmp:
                results[test.__name__].append(test(Path(tmp),seed,args.devices))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(results,f,indent=2,allow_nan=False)
