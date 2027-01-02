"""Calibrate the stream engine on copies of one committed ARIA checkpoint."""
import argparse
from contextlib import closing, redirect_stdout
import gc
import io
import json
import math
from pathlib import Path
import sqlite3
import tempfile
import time

import torch

from aria3 import _train_batches, checkpoint_info, manifest, readonly


def trial(db, items, devices, mode, rows):
    with closing(readonly(db)) as conn:
        offsets = dict(conn.execute("SELECT stream,next_offset FROM cursors"))
    def sync():
        for device in devices.split(","):
            if device.startswith("cuda"):
                torch.cuda.synchronize(device)
    with redirect_stdout(io.StringIO()):
        sync()
        start = time.perf_counter()
        stats = _train_batches(db,items,False,"stream",devices,512,rows,True,.10,32,2,8,scan_mode=mode)
        sync()
        elapsed = time.perf_counter()-start
    with closing(readonly(db)) as conn:
        batches = []
        for stream, end in conn.execute("SELECT stream,next_offset FROM cursors"):
            if end <= offsets.get(stream,0):
                continue
            batches.extend(conn.execute("""SELECT stream,start,end,rows,decoder_target_tokens,
                           replay_records,loss FROM r6_batches WHERE stream=? AND start>=?
                           ORDER BY start""",(stream,offsets.get(stream,0))))
    batches.sort()
    if sum(b[3] for b in batches)!=stats["rows"]:
        raise RuntimeError("Trial cursor accounting mismatch")
    return dict(devices=devices,scan=mode,rows=stats["rows"],targets=stats["decoder_target_tokens"],
                updates=stats["decoder_updates"],retries=stats["retries"],seconds=elapsed,
                rows_per_second=stats["rows"]/elapsed,batches=batches)


def compatible(ref, result):
    if result["retries"] or any(ref[k]!=result[k] for k in ("rows","targets","updates")):
        return False
    if len(ref["batches"])!=len(result["batches"]):
        return False
    for a,b in zip(ref["batches"],result["batches"]):
        if a[:-1]!=b[:-1]:
            return False
        x,y=a[-1],b[-1]
        if x is None or y is None:
            if x!=y:
                return False
        elif not (math.isfinite(x) and math.isfinite(y) and
                  math.isclose(x,y,rel_tol=.002,abs_tol=.002)):
            return False
    return True


def calibrate(db, spec, rows=96):
    if not 1<=rows<=512:
        raise ValueError("Use 1 to 512 calibration rows")
    torch.set_num_threads(1)
    items=manifest(spec)
    results=[]
    with closing(readonly(db)) as src:
        src.execute("BEGIN")
        info=checkpoint_info(src)
        if info["optimizer_steps"] and not info["weight_aware"]:
            raise ValueError("This profile requires a weighted checkpoint")
        count=min(torch.cuda.device_count(),info["blocks"],2)
        configs=["cuda:0"] if count else ["cpu"]
        if count==2:
            configs.insert(0,"cuda:0,cuda:1")
        choices=[(dev,scan) for scan in ("native","packed") for dev in configs]
        # Warm the optimizer and CUDA libraries. Never train on the source.
        warm=set()
        ref=None
        for dev,mode in choices:
            try:
                with tempfile.TemporaryDirectory(dir=db.parent,prefix="aria_probe_") as folder:
                    dest=Path(folder)/"trial.db"
                    with closing(sqlite3.connect(dest)) as dst:
                        src.backup(dst)
                    if dev not in warm:
                        trial(dest,items,dev,"native",min(4,rows))
                        warm.add(dev)
                        with closing(sqlite3.connect(dest)) as dst:
                            src.backup(dst)
                    r=trial(dest,items,dev,mode,rows)
                    if not r["rows"]:
                        return dict(complete=True,trials=[],selected=None)
                    if ref is None and mode=="native" and compatible(r,r):
                        ref=r
                    r["eligible"]=ref is not None and compatible(ref,r)
                    results.append(r)
                    print(dev, mode, round(r["rows_per_second"],2),"rows/s",
                          r["targets"],"targets","eligible" if r["eligible"] else "excluded",
                          flush=True)
            except torch.cuda.OutOfMemoryError:
                print("OOM on trial copy",dev,mode,flush=True)
            finally:
                gc.collect()
                if count:
                    torch.cuda.empty_cache()
    valid=[r for r in results if r["eligible"]]
    if not valid:
        raise RuntimeError("No matching trial completed without retries. Source DB unchanged.")
    fastest=max(valid,key=lambda r:r["rows_per_second"])
    # Stay on the original backend when any advantage is within timing noise.
    if ref and fastest["rows_per_second"]<1.05*ref["rows_per_second"]:
        fastest=ref
    return dict(complete=False,trials=results,selected={k:fastest[k] for k in
                ("devices","scan","rows_per_second")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--rows",type=int,default=96)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(args.out)
    result=calibrate(args.db,args.manifest,args.rows)
    with args.out.open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print("Selection",result["selected"],flush=True)
