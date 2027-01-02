"""Matched warm-start engine benchmark on separate disposable checkpoints."""
import argparse
import json
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
import torch
from aria3 import fresh, train, with_model, eval_language, devices_for, manifest as validate_manifest, digest


def run(manifest, heldout, *, engines=("stream","window"), devices="auto", rows=128,
        profile="tiny", kind="text", weighted=False, trace_dir=None, repeats=1,
        context_windows=2, prompt_windows=8, history_heads=None, batch_rows=None, replay_rate=0.):
    items=validate_manifest(manifest)
    if not heldout.is_file() or rows<1 or repeats<1:
        raise ValueError("Missing held-out data or invalid sample count")
    if batch_rows is None:
        batch_rows=min(rows,64)
    if batch_rows<1 or not 0<=replay_rate<=1:
        raise ValueError("Invalid batch size or replay rate")
    h=digest(heldout)
    if any(h==item[1] for item in items):
        raise ValueError("Held-out content matches a training dataset")
    width,blocks={"tiny":(32,2),"compact":(64,3),"balanced":(128,4),"wide":(256,6)}[profile]
    selected=devices_for(devices)
    cuda=[d for d in selected if d.startswith("cuda:")]
    if trace_dir:
        trace_dir=Path(trace_dir)
        trace_dir.mkdir(parents=True,exist_ok=False)
    def sync():
        for d in cuda:
            torch.cuda.synchronize(d)
    results=[]
    with tempfile.TemporaryDirectory(prefix="aria3_matched_") as tmp:
        root=Path(tmp)
        warm=root/"warm.txt"
        warm.write_text("A warm up line. A warm up line.\n"*2,encoding="utf8")
        spec=root/"warm.json"
        spec.write_text(json.dumps([dict(path=warm.name,kind="text")]),encoding="utf8")
        for i in range(repeats):
            for engine in engines if i%2==0 else reversed(engines):
                if engine not in ("stream","window","reference","auto"):
                    raise ValueError("Invalid engine")
                def create(name):
                    db=root/f"{len(results)}-{name}.db"
                    fresh(db,blocks=blocks,width=width,history_heads=history_heads)
                    return db
                options=dict(engine=engine,devices=devices,batch_rows=batch_rows,replay_rate=replay_rate,
                             weight_aware=weighted,context_windows=context_windows,prompt_windows=prompt_windows)
                if not i:
                    train(create("warm"),spec,limit_rows=2,**options)
                db=create("measured")
                sync()
                for d in cuda:
                    torch.cuda.reset_peak_memory_stats(d)
                activities=[torch.profiler.ProfilerActivity.CPU]
                if cuda:
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                ctx=torch.profiler.profile(activities=activities) if trace_dir else nullcontext()
                with ctx as prof:
                    t=time.perf_counter()
                    stats=train(db,manifest,limit_rows=rows,**options)
                    sync()
                    wall=time.perf_counter()-t
                peak={d:torch.cuda.max_memory_allocated(d) for d in cuda}
                if prof is not None:
                    prof.export_chrome_trace(str(trace_dir/f"{len(results)}-{engine}.json"))
                evaluation,heads=with_model(db,devices,lambda model:(
                    eval_language(model,heldout,kind),model.info()["history_heads"]))
                results.append(dict(engine=engine,repeat=i+1,devices=selected,torch=str(torch.__version__),
                         hardware=[torch.cuda.get_device_name(d) for d in cuda],peak_cuda_bytes=peak,
                         profile=profile,history_heads=heads,weighted=weighted,profiled=bool(trace_dir),
                         batch_rows=batch_rows,replay_rate=replay_rate,
                         context_windows=context_windows,prompt_windows=prompt_windows,wall_seconds=wall,
                         rows_per_second=stats["rows"]/wall,targets_per_second=stats["decoder_target_tokens"]/wall,
                         training=stats,heldout=evaluation))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("heldout",type=Path)
    p.add_argument("--devices",default="auto")
    p.add_argument("--engines",nargs="+",default=["stream","window"])
    p.add_argument("--rows",type=int,default=128)
    p.add_argument("--batch-rows",type=int)
    p.add_argument("--replay-rate",type=float,default=0.)
    p.add_argument("--profile",choices=["tiny","compact","balanced","wide"],default="tiny")
    p.add_argument("--kind",choices=["text","qa","passage","instruction"],default="text")
    p.add_argument("--weighted",action="store_true")
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--trace-dir",type=Path)
    p.add_argument("--history-heads",type=int)
    p.add_argument("--context-windows",type=int,default=2)
    p.add_argument("--prompt-windows",type=int,default=8)
    p.add_argument("--out",type=Path)
    args=vars(p.parse_args())
    dest=args.pop("out")
    if dest and dest.exists():
        raise FileExistsError(dest)
    results=run(**args)
    output=json.dumps(results,indent=2,allow_nan=False)
    if dest:
        with dest.open("x",encoding="utf8") as f:
            f.write(output)
    print(output)


if __name__=="__main__":
    main()
