"""ARIA 3.0 Kaggle entry point. Never invokes legacy R5 training.

Example:
 python kaggle_fast.py --manifest /kaggle/input/mydata/manifest.json --db /kaggle/working/aria_3_fresh.db --init
 python kaggle_fast.py --manifest /kaggle/input/mydata/manifest.json --db /kaggle/working/aria_3_fresh.db
"""
import argparse
import json
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from aria3 import fresh, integrity, readonly, train, checkpoint_info
from aria.cognition import enabled


def backup_database(source, destination, *, require_aria=False):
    """Consistent SQLite snapshot; never overwrite a previous backup."""
    source, destination = Path(source), Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage=Path(tmp)/"snapshot.db"
        with closing(readonly(source)) as src, closing(sqlite3.connect(stage)) as dst:
            src.backup(dst)
            integrity(dst)
            if require_aria or enabled(dst):
                checkpoint_info(dst)
        # Atomic publish that fails if another process created the name.
        os.link(stage,destination)
    return str(destination)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--db", type=Path, default=Path("/kaggle/working/aria_3_fresh.db"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--resume-from",type=Path,help="Restore a verified input checkpoint into a new working DB")
    mode.add_argument("--init", action="store_true", help="Create only when DB does not exist")
    p.add_argument("--profile", choices=("tiny", "compact", "balanced", "wide"), default="compact")
    p.add_argument("--backup", type=Path, help="Create an additional consistent DB snapshot after training")
    p.add_argument("--devices", default=os.getenv("ARIA_DEVICES", "auto"))
    p.add_argument("--engine", choices=("stream", "window", "reference", "auto"), default=os.getenv("ARIA_ENGINE"))
    p.add_argument("--batch-rows", type=int, default=int(os.getenv("ARIA_SAVE_ROWS", "512")))
    p.add_argument("--window", type=int, default=int(os.getenv("ARIA_WINDOW", "32")))
    p.add_argument("--context-windows", type=int, default=int(os.getenv("ARIA_CONTEXT_WINDOWS", "2")))
    p.add_argument("--prompt-windows", type=int, default=int(os.getenv("ARIA_PROMPT_WINDOWS", "8")))
    p.add_argument("--history-heads", type=int)
    p.add_argument("--threads", type=int, default=int(os.getenv("ARIA_THREADS", "1")))
    p.add_argument("--replay-rate", type=float, default=float(os.getenv("ARIA_REPLAY_RATE", ".10")))
    p.add_argument("--limit-rows", type=int)
    p.add_argument("--semantic-only", action="store_true")
    p.add_argument("--weight-aware", action="store_true", default=None)
    args = p.parse_args(argv)
    if not args.manifest.is_file():
        p.error("Manifest missing: " + str(args.manifest))
    if args.backup and (args.backup.exists() or args.backup.is_symlink() or args.backup.resolve()==args.db.resolve()):
        p.error("Choose a new backup name distinct from the working database.")
    existing=args.resume_from or args.db
    if existing.exists() and (args.history_heads is not None or not args.resume_from):
        with closing(readonly(existing)) as db:
            if not args.resume_from:
                integrity(db)
            info=checkpoint_info(db)
            if args.history_heads is not None and info["history_heads"]!=args.history_heads:
                p.error("--history-heads differs from the saved decoder geometry.")
    if args.resume_from:
        if args.db.exists() or args.db.is_symlink():
            p.error("Working database already exists. Omit --resume-from to continue it.")
        backup_database(args.resume_from,args.db,require_aria=True)
    if not args.db.exists():
        if not args.init:
            p.error("Database missing; pass --init to create a fresh ARIA3 database.")
        width, blocks = {"tiny": (32, 2), "compact": (64, 3),
                         "balanced": (128, 4), "wide": (256, 6)}[args.profile]
        fresh(args.db, blocks=blocks, width=width, history_heads=args.history_heads)
    report = train(args.db, args.manifest, semantic_only=args.semantic_only,
                   engine=args.engine, devices=args.devices, batch_rows=args.batch_rows,
                   limit_rows=args.limit_rows, weight_aware=args.weight_aware,
                   threads=args.threads, replay_rate=args.replay_rate, window=args.window,
                   context_windows=args.context_windows, prompt_windows=args.prompt_windows)
    if args.backup:
        report["backup"] = backup_database(args.db, args.backup)
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    main()
