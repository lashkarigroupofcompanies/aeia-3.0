"""Goal-only compositional proofs on previously unseen chains and entities."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import tempfile
import torch

from aria3 import fresh, readonly, integrity
from aria.cognition.evaluate import evaluate
from aria.cognition.deliberate import deliberate
from .learning_audit import teach


def build(depths=(8,16,32,64), per_depth=3, distractors=132):
    rules, facts, cases=[],[],[]
    for n in range(2,max(depths)+1):
        prev="start" if n==2 else f"prefix{n-1}"
        for i in range(2):
            key=f"lesson{n}_{i}_"
            a,b,c=[key+x for x in "abc"]
            # Even and odd steps use opposite orientations. Each lesson
            # contains only two edges, never a complete held-out chain.
            edge=[b,f"edge{n}",c] if n%2 else [c,f"edge{n}",b]
            rules.append(dict(family=f"chain{n}",premises=[edge,[a,prev,b]],
                              output=[a,f"prefix{n}",c]))
    for n in depths:
        for i in range(distractors):
            facts.append(dict(subject=f"noise{n}_{i}",relation=f"edge{n}",value=f"decoy{n}_{i}"))
    for i in range(per_depth):
        for condition in ("complete","gap","contradicted"):
            key=f"held{i}_{condition}_"
            for n in range(1,max(depths)+1):
                if condition=="gap" and n==min(depths)//2:
                    continue
                a,b=key+str(n-1),key+str(n)
                if n%2==0:
                    a,b=b,a
                row=dict(subject=a,relation="start" if n==1 else f"edge{n}",value=b)
                facts.append(row)
                if condition=="contradicted" and n==min(depths)//2:
                    facts.append(dict(row,negative=True))
            for n in depths:
                test=dict(query=dict(subject=key+"0",relation=f"prefix{n}"),
                          category=f"{condition}_{n}")
                if condition=="complete":
                    test["expected"]=key+str(n)
                else:
                    test["expected_stop"]="unknown"
                cases.append(test)
    return rules,facts,cases


def probe(root,devices="cpu",seed=3407):
    rules,facts,cases=build()
    db=root/"goal.db"
    fresh(db,blocks=2,width=32,lr=.004,seed=seed)
    streams=[]
    stats=teach(root,db,streams,rules,"rule_example",devices,0.)
    data=teach(root,db,streams,facts,"fact",devices,0.,semantic_only=True)
    with closing(readonly(db)) as c:
        c.execute("BEGIN")
        integrity(c)
        result=evaluate(c,cases,include_items=True)
        case=next(r for r in cases if r["category"]=="complete_64")
        checked=deliberate(c,case["query"])
        return dict(torch=str(torch.__version__),devices=devices,seed=seed,
                    training=stats,evidence_rows=data["rows"],
                    accepted_rules=c.execute("SELECT count(*) FROM r6_rules WHERE status='accepted'").fetchone()[0],
                    evaluation=result,final_check=dict(verified=checked["verified"],
                    match=checked.get("answer")==case["expected"],passes=len(checked["deliberation"])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--devices",default="cpu")
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:
        report=probe(Path(t),args.devices)
    print(report["evaluation"]["overall"],report["final_check"])
    with args.out.open("x",encoding="utf8") as out:
        json.dump(report,out,indent=2,allow_nan=False)


if __name__=="__main__":
    main()
