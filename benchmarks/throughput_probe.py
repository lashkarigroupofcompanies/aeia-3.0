"""Reproducible short-text throughput probe compatible with the prior ARIA3 trainer."""
import argparse
import inspect
import json
import statistics
import tempfile
import time
from pathlib import Path

import torch
from aria3 import fresh, train, with_model, eval_language, devices_for


def run(devices, engine, repeats):
    selected=devices_for(devices)
    cuda=[x for x in selected if x.startswith("cuda:")]
    def sync():
        for d in cuda:
            torch.cuda.synchronize(d)
    torch.set_num_threads(1)
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        spec=root/"manifest.json"
        spec.write_text(json.dumps([dict(path="train.txt",kind="text")]),encoding="utf8")
        held=root/"held.txt"
        held.write_text("At noon the blue train left platform 4 near the old town.\n"
                        "At dawn the red train left platform 1 near the old town.\n",encoding="utf8")
        # The same words occur in training, in different combinations.
        rows=[f"At {['dawn','noon'][i%2]} the {['blue','red','green'][i%3]} train left platform {i%6} near the old town.\n"
              for i in range(96)]
        for i in range(repeats+1):
            (root/"train.txt").write_text("".join(rows if i else rows[:4]),encoding="utf8")
            db=root/f"probe-{i}.db"
            kw=dict(history_heads=1) if "history_heads" in inspect.signature(fresh).parameters else {}
            fresh(db,blocks=3,width=64,seed=3407,**kw)
            sync()
            t=time.perf_counter()
            stats=train(db,spec,devices=devices,engine=engine,weight_aware=True,
                        batch_rows=512,window=32,replay_rate=.1,threads=1)
            sync()
            elapsed=time.perf_counter()-t
            if i:
                result=with_model(db,devices,lambda m:eval_language(m,held,"text"))
                results.append(dict(seconds=elapsed,rows_per_second=stats["rows"]/elapsed,
                                    rows=stats["rows"],targets=stats["decoder_target_tokens"],
                                    updates=stats["decoder_updates"],loss=result["loss"],
                                    oov=result["oov_targets"]))
    return dict(torch=str(torch.__version__),devices=selected,engine=engine,profile="compact",
                history_heads=1,weighted=True,measurements=results,
                median_rows_per_second=statistics.median(x["rows_per_second"] for x in results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--devices",default="cpu")
    p.add_argument("--engine",choices=["stream","window"],default="stream")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if a.repeats<1 or a.out.exists():
        p.error("Set positive repeats and a fresh output path")
    z=run(a.devices,a.engine,a.repeats)
    print(z)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(z,f,indent=2,allow_nan=False)
