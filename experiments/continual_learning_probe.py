"""Disposable sequential A->B learning and retention probe for ARIA 3.0.

One common trained checkpoint is copied to both arms. Phase B is identical
except for replay. Exact prompts are memorization probes; unseen paraphrases
are held-out prompt variants of the same facts, not independent world knowledge.
Structured facts are separately observed exactly once. Never opens db/.
"""
import argparse
import json
import sqlite3
import sys
import tempfile
import time
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aria3 import fresh, train, readonly, with_model, eval_language
from aria.cognition import Engine
from aria.query import Query

A = (("What color is lantern one?", "amber"),
     ("What color is lantern two?", "violet"))
B = (("What color is lantern three?", "jade"),
     ("What color is lantern four?", "silver"))
A_PARA = (("Which shade does lantern one have?", "amber"),
          ("Which shade does lantern two have?", "violet"))
B_PARA = (("Which shade does lantern three have?", "jade"),
          ("Which shade does lantern four have?", "silver"))
GRAPH_A = (
    dict(subject="Demo Box", relation="holds", value="Copper"),
    dict(subject="Demo Tree", relation="colour", value="green"),
    dict(subject="Demo Nia", relation="lives_in", value="Westridge"),
)
GRAPH_B = (
    dict(subject="Demo Key", relation="located_in", value="Drawer"),
    dict(subject="Demo Nia", relation="lives_in", value="Eastridge"),
)
DATA_PORTIONS = {
    "old_exact": A, "old_paraphrase": A_PARA,
    "new_exact": B, "new_paraphrase": B_PARA,
}

def jsonl(path, rows):
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows),
                    encoding="utf-8")

def qa(rows, rounds=1):
    return [dict(question=q, answer=a) for _ in range(rounds) for q, a in rows]

def prepare(root, a_rounds, b_rounds):
    jsonl(root / "a_graph.jsonl", GRAPH_A)
    jsonl(root / "b_graph.jsonl", GRAPH_B)
    jsonl(root / "a_qa.jsonl", qa(A, a_rounds))
    jsonl(root / "b_qa.jsonl", qa(B, b_rounds))
    for label, items in DATA_PORTIONS.items():
        # Exact probes are intentionally repeats of trained items, not heldout.
        # The unique-item probe file is distinct from the repeated training file.
        jsonl(root / (label + ".jsonl"), qa(items))
    data_a = [
        dict(name="A_graph", path="a_graph.jsonl", kind="fact", trust=.95),
        dict(name="A_qa", path="a_qa.jsonl", kind="qa", trust=.95),
    ]
    data_b = [
        dict(name="B_graph", path="b_graph.jsonl", kind="fact", trust=.95),
        dict(name="B_qa", path="b_qa.jsonl", kind="qa", trust=.95),
    ]
    (root / "a_manifest.json").write_text(json.dumps(data_a), encoding="utf-8")
    (root / "ab_manifest.json").write_text(json.dumps(data_a + data_b), encoding="utf-8")

def score_graph(path):
    queries = {
        "old_box": (GRAPH_A[0], "Copper"),
        "old_tree": (GRAPH_A[1], "green"),
        "conflicting_place": (GRAPH_A[2], "Westridge"),
        "new_key": (GRAPH_B[0], "Drawer"),
    }
    with closing(readonly(path)) as db:
        engine = Engine(db)
        result = {}
        for name, (fact, expected) in queries.items():
            out = engine.ask(dict(subject=fact["subject"], relation=fact["relation"]))
            answer = out.get("answer", "")
            stop = out.get("stop")
            # For conflicting_place the pre-B expected answer is Westridge;
            # after B the correct behavior is abstention, assessed separately.
            result[name] = dict(answer=answer, stop=stop, expected=expected,
                                matches_initial=answer.casefold() == expected.casefold())
        result["unaffected_old_retained"] = sum(
            result[k]["matches_initial"] for k in ("old_box", "old_tree"))
        result["new_fact_correct"] = bool(result["new_key"]["matches_initial"])
        result["conflict_abstained"] = result["conflicting_place"]["stop"] in (
            "ambiguous", "conflict")
        result["graph_assertions"] = db.execute(
            "SELECT count(*) FROM r6_assertions").fetchone()[0]
        result["replay_buffer_records"] = db.execute(
            "SELECT count(*) FROM r6_replay").fetchone()[0]
        result["actual_B_replayed"] = db.execute(
            "SELECT COALESCE(sum(replay_records),0) FROM r6_batches WHERE stream LIKE 'r6:B_qa:%'").fetchone()[0]
        return result

def score_neural(path, root):
    def probe(model):
        scores = {}
        for label, rows in DATA_PORTIONS.items():
            # eval_language supplies teacher-forced loss; exact files below
            # are intentionally seen items. OOV targets map to unknown class.
            likelihood = eval_language(model, root / (label + ".jsonl"), "qa")
            likelihood.pop("method", None)
            outputs = [Query(model).answer(q, grounded=False, dialogue=True,
                                            max_tokens=6)["answer"] for q, _ in rows]
            correct = sum(o.strip().casefold() == a.casefold()
                          for o, (_, a) in zip(outputs, rows))
            scores[label] = dict(
                prompt_kind="trained-form (memorization)" if label.endswith("exact")
                            else "unseen paraphrase",
                expected=[a for _, a in rows], questions=[q for q, _ in rows],
                generated=outputs, exact_matches=correct, total=len(rows),
                exact_accuracy=correct/len(rows), **likelihood)
        return dict(groups=scores, model=model.info())
    return with_model(path, "cpu", probe)

def snapshot(path, root):
    return dict(neural=score_neural(path, root), graph=score_graph(path))

def clone(source, target):
    # SQLite backup preserves the common committed snapshot, independent of WAL mode.
    with closing(readonly(source)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)

def delta(before, after):
    result = {}
    for label in DATA_PORTIONS:
        old, new = before["neural"]["groups"][label], after["neural"]["groups"][label]
        result[label] = dict(
            exact_matches_delta=new["exact_matches"]-old["exact_matches"],
            loss_delta=new["loss"]-old["loss"],
            comparable_target_vocabulary=old["oov_targets"]==new["oov_targets"])
    return result

def run(a_rounds=64, b_rounds=48, replay_rate=.25):
    if not 2 <= a_rounds <= 512 or not 2 <= b_rounds <= 512:
        raise ValueError("Round counts must be 2..512")
    if not 0 < replay_rate <= .25:
        raise ValueError("Replay arm rate must be in (0,.25]")
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="aria3-continual-probe-") as tmp:
        root = Path(tmp)
        prepare(root, a_rounds, b_rounds)
        base = root / "common.db"
        off = root / "no_replay.db"
        on = root / "with_replay.db"
        fresh(base, 2, width=32, lr=.004, history_limit=16, anchor_limit=8, seed=3407)
        settings = dict(devices="cpu", threads=1, batch_rows=16, engine="stream", window=32)
        base_train = train(base, root / "a_manifest.json", replay_rate=0., **settings)
        baseline = snapshot(base, root)
        clone(base, off)
        clone(base, on)
        arms = {}
        for label, db, rate in (("no_replay", off, 0.), ("with_replay", on, replay_rate)):
            summary = train(db, root / "ab_manifest.json", replay_rate=rate, **settings)
            after = snapshot(db, root)
            arms[label] = dict(replay_rate=rate, training=summary, after=after,
                               change_from_common_A=delta(baseline, after))
        replay_delta = {
            key: dict(
                exact_matches_with_minus_without=
                    arms["with_replay"]["after"]["neural"]["groups"][key]["exact_matches"]-
                    arms["no_replay"]["after"]["neural"]["groups"][key]["exact_matches"],
                loss_with_minus_without=
                    arms["with_replay"]["after"]["neural"]["groups"][key]["loss"]-
                    arms["no_replay"]["after"]["neural"]["groups"][key]["loss"])
            for key in DATA_PORTIONS}
        return dict(
            method="One common fresh tiny GRU phase-A checkpoint; two phase-B arms with identical new examples, same engine/settings, replay off/on; extra replay compute is intentional.",
            limitations=[
                "Synthetic two QA mappings per phase; trained-form accuracy measures memorization, not general intelligence.",
                "Unseen paraphrases are alternative wording of the same mappings, not new world facts or a broad reasoning benchmark.",
                "Before/after change for phase-B loss may compare unknown targets with known ones; report OOV separately.",
                "Single seed/sequence; replay benefit is measured case by case, not assumed. Results cannot establish lifelong neural retention.",
                "Graph assertions are observed once each, independent of repeated QA and neural replay."
            ],
            settings=dict(seed=3407, width=32, blocks=2, lr=.004,
                          a_rounds=a_rounds, b_rounds=b_rounds,
                          a_training_qa_rows=len(A)*a_rounds, b_training_qa_rows=len(B)*b_rounds,
                          replay_rate_with=replay_rate, **settings),
            common_A_training=base_train,
            baseline_after_A=baseline, arms=arms, replay_delta=replay_delta,
            seconds=time.perf_counter()-start)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a-rounds",type=int,default=64)
    parser.add_argument("--b-rounds",type=int,default=48)
    parser.add_argument("--replay-rate",type=float,default=.25)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    result=run(args.a_rounds,args.b_rounds,args.replay_rate)
    text=json.dumps(result,indent=2,ensure_ascii=False)
    print(text)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            f.write(text+"\n")
