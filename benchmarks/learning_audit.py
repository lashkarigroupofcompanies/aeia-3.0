"""Matched, fresh-DB probes. Run python -m benchmarks.learning_audit --out results.json."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile
import torch
from aria3 import train, fresh, with_model, readonly, integrity, eval_language
from aria.cognition import Engine
from aria.cognition.evaluate import evaluate
from aria.learning import ASK, REPLY, tokenize
from aria.query import Query
from aria.reasoning.modern_objective import rank_path


def write(path, records):
    path.write_text("".join(json.dumps(x)+"\n" for x in records), encoding="utf8")
    return path


def teach(root, db, streams, rows, kind, devices, rate, **kw):
    name = "part"+str(len(streams))+".jsonl"
    write(root/name,rows)
    streams.append(dict(path=name,kind=kind,trust=.95))
    spec=root/"train.json"
    spec.write_text(json.dumps(streams),encoding="utf8")
    return train(db,spec,devices=devices,engine="window",batch_rows=16,replay_rate=rate,**kw)


@torch.inference_mode()
def inspect_answers(model, rows):
    hits = 0
    for row in rows:
        prediction=Query(model).answer(row["question"],grounded=False,dialogue=True,max_tokens=5)
        hits+=int(prediction["answer"].casefold()==row["answer"].casefold())
    return {"exact":hits,"count":len(rows)}


def continual(root, seed, devices, replay, width):
    db=root/"learner.db"
    fresh(db,blocks=2,width=width,lr=.004,seed=seed)
    streams=[]
    old=[dict(question="label "+x,answer=y,semantic=False)
         for x,y in zip(("oak","ash","elm","fir"),("red","blue","green","pink"))]
    new=[dict(question="label "+x,answer=y,semantic=False)
         for x,y in zip(("rock","sand","clay","snow"),("gray","gold","brown","white"))]
    unseen=[dict(question="please "+r["question"],answer=r["answer"]) for r in old]
    held=write(root/"paraphrases.jsonl",unseen)
    def assess(m):
        return dict(old=inspect_answers(m,old),unseen=inspect_answers(m,unseen),
                    heldout=eval_language(m,held,"qa"),model=m.info())
    first=teach(root,db,streams,old*8,"qa",devices,0.)
    before=with_model(db,devices,assess)
    second=teach(root,db,streams,new*8,"qa",devices,replay)
    after=with_model(db,devices,assess)
    after["new"]=with_model(db,devices,lambda m:inspect_answers(m,new))
    return dict(seed=seed,width=width,replay_rate=replay,before=before,after=after,
                lost_exact=before["old"]["exact"]-after["old"]["exact"],
                heldout_loss_delta=after["heldout"]["loss"]-before["heldout"]["loss"],
                training=[first,second])


def transfer(root,seed,devices):
    db=root/"reasoning.db"
    fresh(db,width=32,blocks=2,lr=.004,seed=seed)
    streams=[]
    # A common second edge, variable first edges. Two combinations withheld.
    patterns=[("walk","north","arrive"),("ride","north","arrive"),
              ("walk","south","leave"),("fly","south","leave")]
    cases=[("ride","south","leave"),("fly","north","arrive")]
    demonstrations=[]
    for i,(a,b,c) in enumerate(patterns):
        for j in range(3):
            t="e"+str(i)+str(j)
            demonstrations.append(dict(family="f"+str(i),premises=[[t+"x",a,t+"y"],[t+"y",b,t+"z"]],
                                       output=[t+"x",c,t+"z"]))
    # Never feed withheld cases to the rule inducer or decoder.
    first=teach(root,db,streams,demonstrations,"rule_example",devices,0.)
    def path_probe(m):
        def hit(row):
            a,b,c=row
            z=rank_path(m,[a,b],["arrive","leave"],use_graph=False)
            return bool(z["ranked"] and z["ranked"][0][0]==c)
        return dict(seen_correct=sum(map(hit,patterns)),seen=len(patterns),
                    unseen_correct=sum(map(hit,cases)),unseen=len(cases),choices=2)
    neural=with_model(db,devices,path_probe)
    facts, tests=[],[]
    for i in range(24):
        a,b,c=patterns[i%4]
        t="held"+str(i)
        facts.extend([dict(subject=t+"x",relation=a,value=t+"y"),
                      dict(subject=t+"y",relation=b,value=t+"z"),
                      dict(subject=t+"x",relation="distractor",value=t+"noise")])
        tests.append(dict(query=dict(subject=t+"x",relation=c),expected=t+"z",category="unseen_entities"))
        tests.append(dict(query=dict(subject=t+"noise",relation=c),expected_stop="unknown",category="missing_link"))
    for depth in (8,16,32,64):
        for j in range(3):
            t=f"chain{depth}case{j}_"
            for i in range(depth):
                facts.extend([dict(subject=t+str(i),relation="step",value=t+str(i+1)),
                              dict(subject=t+str(i),relation="back",value=t+"0")])
            tests.append(dict(query=dict(subject=t+"0",path=["step"]*depth),expected=t+str(depth),category="given_path"))
            tests.append(dict(query=dict(subject=t+"0",path=["step"]*(depth+1)),expected_stop="unknown",category="past_end"))
    teach(root,db,streams,facts,"fact",devices,0.,semantic_only=True)
    with closing(readonly(db)) as c:
        integrity(c)
        result=evaluate(c,tests)
    return dict(seed=seed,training=first,graph=result,neural=neural)


@torch.inference_mode()
def margin(model,question,correct,wrong):
    lookup=model.memory.frequency.lookup
    state=None
    for t in [ASK,*tokenize(question),REPLY]:
        logits,state,_,_=model.step(lookup(t) or 0,state,t)
    return float(logits[lookup(correct)]-logits[lookup(wrong)])


def correction(root,seed,devices):
    db=root/"correct.db"
    fresh(db,width=32,blocks=2,lr=.004,seed=seed)
    streams=[]
    q="What is the capital of Norland?"
    teach(root,db,streams,[dict(question=q,answer="Oldtown",semantic=False)]*3,"qa",devices,0.)
    teach(root,db,streams,[dict(subject="Norland",relation="capital",value="Nova")],"fact",devices,0.)
    def measure(m):
        return margin(m,q,"Nova","Oldtown")
    before=with_model(db,devices,measure)
    stats=teach(root,db,streams,[dict(question=q,expected="Nova")],"feedback",devices,0.)
    after=with_model(db,devices,measure)
    return dict(before=before,after=after,improved=after>before,lessons=stats["validated_lessons"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[3407,71,903])
    p.add_argument("--widths",type=int,nargs="+",default=[32])
    p.add_argument("--devices",default="cpu")
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    report={"torch":str(torch.__version__),"devices":args.devices,"transfer":[],"continual":[],"correction":[]}
    for seed in args.seeds:
        for topic,fn in [("transfer",transfer),("correction",correction)]:
            with tempfile.TemporaryDirectory() as t:
                report[topic].append(fn(Path(t),seed,args.devices))
        for width in args.widths:
            for rate in (0.,.10,.25):
                with tempfile.TemporaryDirectory() as t:
                    report["continual"].append(continual(Path(t),seed,args.devices,rate,width))
    with args.out.open("x",encoding="utf8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print("Wrote",args.out)


if __name__=="__main__":
    main()
