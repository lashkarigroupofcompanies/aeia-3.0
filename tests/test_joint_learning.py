"""Integration tests use the production trainer and disposable checkpoints."""
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from contextlib import closing
import torch
from aria3 import fresh, train, with_model, readonly, digest, integrity
from aria.cognition import Engine, Graph, initialize
from aria.cognition.instructions import instruction
from aria.cognition.pipeline import rehearsal_allowed
from aria.cognition.supervision import signed_chain
from aria.learning import Learner, ASK, REPLY, END
from aria.memory import Memory
from aria.reasoning.modern_objective import hybrid_answer, rank_path


def demo(t,positive=True):
    return dict(type="rule_example",family="links",positive=positive,
                premises=[[t+"b","second",t+"c"],[t+"a","first",t+"b"]],
                output=[t+"a","dest",t+"c"])


class JointLearning(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        root=tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root=Path(root.name)
        self.db=self.root/"test.db"
        self.manifest=self.root/"manifest.json"
        self.items=[]
        fresh(self.db,blocks=2,width=32,lr=.003)

    def append(self, rows, kind="mixed", trust=.95, source=None):
        f=self.root/("data%d"%len(self.items))
        f.write_text("".join((x if isinstance(x,str) else json.dumps(x))+"\n" for x in rows),encoding="utf8")
        self.items.append(dict(path=f.name,kind=kind,trust=trust,source=source or f.name))
        self.manifest.write_text(json.dumps(self.items),encoding="utf8")
        return "r6:"+f.name+":"+digest(f)

    def fit(self,**config):
        return train(self.db,self.manifest,devices="cpu",replay_rate=0,**config)

    def test_evidence_only_and_no_truth_from_prose(self):
        self.append(["Ada lives in Rome."],"text")
        self.assertEqual(self.fit()["evidence_targets"],0)
        self.append([dict(subject="Ona",relation="city_code",value="Vega")],"fact")
        report=self.fit()
        self.assertEqual((report["evidence_targets"],report["ranking_updates"]),(1,1))
        with closing(readonly(self.db)) as db:
            integrity(db)
            self.assertEqual(db.execute("SELECT count(*) FROM r6_assertions WHERE status='observed'").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT count(*) FROM r6_supervision").fetchone()[0],1)
            self.assertEqual(db.execute("SELECT count(*) FROM words WHERE token='city_code'").fetchone()[0],1)
        self.assertEqual(self.fit()["decoder_updates"],0)

    def test_conflict_expiry_qualifiers_and_semantic_optout(self):
        f=dict(type="fact",subject="X",relation="capital",value="Y")
        self.append([f,dict(f,value="Z"),dict(f,subject="L",valid_to=1),
                     dict(f,subject="K",qualifiers={"place":"A"}),dict(f,subject="G",negative=True),
                     dict(type="qa",subject="H",relation="capital",question="one?",answer="two",semantic=False)])
        self.assertEqual(self.fit()["ranking_updates"],0)

    def test_inverse_and_weight_provenance(self):
        self.append([dict(subject="Lamp",relation="owns",question="Who owns Lamp?",answer="Anya",direction="inverse")],"qa")
        self.assertEqual(self.fit()["evidence_targets"],1)
        with closing(readonly(self.db)) as db:
            row=db.execute("""SELECT n.label,v.label,s.weight FROM r6_supervision s JOIN r6_assertions a ON a.id=CAST(s.reference AS INTEGER)
              JOIN r6_nodes n ON n.id=a.subject JOIN r6_nodes v ON v.id=a.object""").fetchone()
            self.assertEqual(row[:2],("Anya","Lamp"))
            self.assertAlmostEqual(row[2],.95*.85)

    def test_independent_review_unlocks_weak_signal(self):
        origin=self.append(["Ada lives in Rome."],"text",trust=.5)
        self.assertEqual(self.fit()["ranking_updates"],0)
        self.append([dict(target_stream=origin,target_byte=0,verdict="support",confidence=1.)],"evidence_review")
        self.assertEqual(self.fit()["evidence_targets"],1)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT status FROM r6_assertions").fetchone()[0],"observed")
        self.append([dict(target_stream=origin,target_byte=0,verdict="contradict",confidence=1.)],"evidence_review")
        self.assertEqual(self.fit()["ranking_updates"],0)

    def test_induction_transfer_counterexample(self):
        self.append([demo("t"),demo("u")])
        stats=self.fit()
        self.assertEqual(stats["composition_targets"],1)
        self.assertEqual(stats["validated_lessons"],2)
        self.append([dict(subject="newa",relation="first",value="newb"),
                     dict(subject="newb",relation="second",value="newc")],"fact")
        self.fit()
        q=dict(subject="newa",relation="dest")
        z=with_model(self.db,"cpu",lambda m:hybrid_answer(m,q))
        self.assertEqual(z["answer"],"newc")
        self.assertIn("rule_cosines",z["neural"])
        rank=with_model(self.db,"cpu",lambda m:rank_path(m,["first","second"],["dest","second"]))
        self.assertFalse(rank["verified"])
        self.assertEqual(len(rank["ranked"]),2)
        self.append([demo("revoked",False)])
        self.assertEqual(self.fit()["composition_targets"],0)
        with closing(readonly(self.db)) as db:
            self.assertEqual(Engine(db).ask(q)["stop"],"unknown")
            self.assertEqual(db.execute("SELECT count(*) FROM r6_assertions").fetchone()[0],2)

    def test_sequence_and_operator(self):
        rows=[dict(type="sequence_example",family="jumps",prefix=x,next=y) for x,y in
              [([4,10,16,22],28),([5,9,13,17],21)]]
        rows.extend(dict(type="rule_example",family="sum",inputs=x,output=y) for x,y in [([4,7],11),([3,6],9)])
        self.append(rows)
        self.assertEqual(self.fit()["validated_lessons"],4)
        with closing(readonly(self.db)) as db:
            self.assertEqual(Engine(db).ask(dict(sequence=[1,11,21,31],family="jumps"))["answer"],"41")
            self.assertEqual(Engine(db).ask(dict(operation="sum",inputs=[1,17]))["answer"],"18")

    def test_scoped_feedback_and_stale_replay(self):
        q="What is the capital of Norland?"
        self.append([dict(subject="Norland",relation="capital",value="Nova")],"fact",source="a")
        self.fit()
        self.append([dict(question=q,expected="Nova")],"feedback",source="a")
        self.assertEqual(self.fit()["validated_lessons"],0)
        self.append([dict(question=q,expected="Wrong"),dict(question=q,expected="Nova")],"feedback",source="b")
        r=self.fit()
        self.assertEqual(r["validated_lessons"],1)
        self.assertGreaterEqual(r["decoder_target_tokens"],2)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT sum(completed) FROM r6_feedback").fetchone()[0],1)
            self.assertFalse(rehearsal_allowed(db,(q,"Wrong"),"global"))
            self.assertTrue(rehearsal_allowed(db,(q,"Nova"),"global"))

    def test_text_dialogue_resume_and_blank_boundary(self):
        self.append(["Prompter: what colour?", "Assistant: violet", "User: next", "", "Assistant: orange"],"text")
        self.fit(batch_rows=1,limit_rows=1,engine="stream")
        with self.assertRaisesRegex(ValueError,"Learning policy"):
            self.fit(batch_rows=1,prompt_windows=10)
        z=self.fit(batch_rows=1)
        self.assertEqual(z["paired_turns"],1)
        with closing(readonly(self.db)) as db:
            rows=[json.loads(r[0]) for r in db.execute("SELECT payload FROM r6_replay")]
            self.assertIn(["what colour?","violet"],rows)
            self.assertNotIn(["next","orange"],rows)
            self.assertEqual(db.execute("SELECT count(*) FROM r6_turn").fetchone()[0],0)

    def test_instruction_formats_and_rollback(self):
        self.append([dict(instruction="classify",input="cat",output="animal"),
                     dict(prompt="translate",completion="bonjour"),
                     dict(messages=[dict(role="user",content="hi"),dict(role="assistant",content="hello")])],"instruction")
        self.assertEqual(self.fit()["decoder_target_tokens"],6)
        self.assertEqual(with_model(self.db,"cpu",lambda m:m.info())["history_heads"],4)
        with self.assertRaises(ValueError):
            instruction({"messages":[{"role":"user","content":"waiting"}]})
        self.append([demo("p"),demo("q"),dict(type="instruction",prompt="bad")])
        with self.assertRaises(ValueError):
            self.fit()
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM r6_examples").fetchone()[0],0)

    def test_long_gradient_all_engines(self):
        tokens=[ASK,"signal",*(["filler"]*22),REPLY,"blue",END]
        for engine in ("window","stream","reference"):
            with closing(Memory(str(self.db))) as m:
                model=Learner(m)
                model.engine=engine
                seen=[]
                orig=model._source_input
                def capture(idx,surface,batch):
                    x=orig(idx,surface,batch)
                    if idx==m.frequency.lookup("signal"):
                        x.retain_grad()
                        seen.append(x)
                    return x
                model._source_input=capture
                with m.batch(engine,0,1):
                    model.train_document(tokens,4,answer_only=True,prompt_windows=8)
                    model.save()
                self.assertGreater(float(seen[0].grad.norm()),0,engine)

    def test_path_budget_and_direction(self):
        self.assertEqual(signed_chain(dict(head=["$0","r","$2"],body=[["$1","x","$0"],["$1","y","$2"]])),
                         ((("x",-1),("y",1)),"r"))
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("BEGIN")
            initialize(db)
            g=Graph(db)
            for i in range(64):
                g.add(str(i),"next",str(i+1),stream="long",byte=i)
            z=Engine(db).ask(dict(subject="0",path=["next"]*64,depth=150),budget=2048)
            self.assertEqual(z["answer"],"64")

    def test_emotion_and_mixed_demo(self):
        self.append([dict(type="emotion",subject="Uma",label="delight",text="I feel great",intensity=.85)])
        z=self.fit()
        self.assertEqual((z["validated_lessons"],z["evidence_targets"]),(1,1))
        self.assertGreater(z["decoder_target_tokens"],0)
        with closing(readonly(self.db)) as db:
            self.assertEqual(Engine(db).ask(dict(subject="Uma",relation="emotion_state"))["answer"],"delight")

    def test_correction_margin_after_wrong_response(self):
        from benchmarks.learning_audit import correction
        z=correction(self.root, 431, "cpu")
        self.assertEqual(z["lessons"],1)
        self.assertGreater(z["after"],z["before"])

    def test_replay_guard_and_matched_targets(self):
        from aria.cognition.pipeline import replay_sample,retain_replay
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("BEGIN")
            initialize(db)
            db.execute("INSERT INTO r6_streams VALUES(0,'a','h','qa','demo',.95)")
            retain_replay(db,[("label","one")],"r6:a:h")
            self.assertEqual(replay_sample(db,"x",0,1,scoped=True),[("demo",("label","one"))])

    def test_relation_profiles_require_consistent_evidence(self):
        from aria.cognition.supervision import relation_peers
        cases=[(((r,1),(partner,1)),head,.9) for r in ("a","b")
               for partner,head in [("red","one"),("blue","two")]]
        self.assertEqual(relation_peers(cases)["a"],["a","b"])
        self.assertNotIn("a",relation_peers(cases[:3]))
        self.assertNotIn("a",relation_peers(cases+[(cases[0][0],"different",.95)]))
        self.assertNotIn("a",relation_peers([(p,h,.1) for p,h,_ in cases]))

    def test_read_only_inference_on_invalid_file(self):
        bad=self.root/"other.db"
        with closing(sqlite3.connect(bad)) as db:
            db.execute("CREATE TABLE untouched(id)")
        snapshot=digest(bad)
        with self.assertRaises((ValueError,sqlite3.OperationalError)):
            with_model(bad,"cpu",lambda m:m.info())
        self.assertEqual(digest(bad),snapshot)

    def test_all_verified_objects_reach_learning_beyond_display_cap(self):
        self.append([dict(subject="Mina",relation="knows",value="name"+str(i))
                     for i in range(45)],"fact")
        self.assertEqual(self.fit()["evidence_targets"],45)
        with closing(readonly(self.db)) as db:
            z=Graph(db).resolve("Mina","knows")
            self.assertEqual((len(z["values"]),len(z["trace"])),(45,20))
            self.assertEqual(db.execute("SELECT count(*) FROM r6_supervision").fetchone()[0],45)

    def test_pending_rule_lessons_survive_restart_without_repeat(self):
        self.append([demo("A"),demo("B"),demo("A")])
        self.assertEqual(self.fit(batch_rows=1,limit_rows=1)["validated_lessons"],0)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM r6_pending_lessons").fetchone()[0],1)
        self.assertEqual(self.fit(batch_rows=1)["validated_lessons"],2)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM r6_pending_lessons").fetchone()[0],0)
            self.assertEqual(db.execute("SELECT count(*) FROM r6_supervision WHERE kind='rule_example'").fetchone()[0],2)

    def test_pending_sequence_lessons_survive_restart_without_repeat(self):
        rows=[dict(type="sequence_example",family="jumps",prefix=x,next=y) for x,y in
              [([4,10,16,22],28),([5,9,13,17],21)]]
        self.append(rows+[rows[0]])
        self.assertEqual(self.fit(batch_rows=1,limit_rows=1)["validated_lessons"],0)
        self.assertEqual(self.fit(batch_rows=1)["validated_lessons"],2)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM r6_pending_lessons").fetchone()[0],0)

    def test_feedback_before_fact_uses_original_source_across_resume(self):
        q="What is the capital of Norland?"
        f=dict(subject="Norland",relation="capital",value="Nova")
        self.append([dict(question=q,expected="Nova")],"feedback",source="reviewer")
        self.assertEqual(self.fit()["validated_lessons"],0)
        self.append([f],"fact",source="reviewer")
        self.assertEqual(self.fit()["validated_lessons"],0)
        self.append([dict(f,weight=.97)],"fact",source="curator")
        self.assertEqual(self.fit()["validated_lessons"],1)
        self.append([dict(f,weight=.93)],"fact",source="third")
        self.assertEqual(self.fit()["validated_lessons"],0)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT source FROM r6_feedback_origins").fetchone(),("reviewer",))
            self.assertEqual(db.execute("SELECT completed FROM r6_feedback").fetchone(),(1,))

    def test_distinct_emotion_excerpts_preserved(self):
        self.append([dict(type="emotion",subject="Uma",label="joy",text=t)
                     for t in ("What a great day","I am delighted")])
        r=self.fit()
        self.assertEqual((r["validated_lessons"],r["evidence_targets"]),(2,1))

    def test_malformed_chat_cannot_begin_with_an_assistant(self):
        with self.assertRaises(ValueError):
            instruction({"messages":[{"role":role,"content":"hi"}
                        for role in ("assistant","user","assistant")]})

    def test_wrong_training_db_remains_unmodified(self):
        bad=self.root/"wrong.db"
        with closing(sqlite3.connect(bad)) as db:
            db.execute("CREATE TABLE keep(id)")
        snapshot=digest(bad)
        self.append(["Hello."],"text")
        with self.assertRaisesRegex(ValueError,"Not an ARIA3"):
            train(bad,self.manifest,devices="cpu")
        self.assertEqual(digest(bad),snapshot)

    def test_audit_and_backup_reject_missing_decoder_chunk(self):
        import aria3,kaggle_fast
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DELETE FROM decoder WHERE id=2")
            db.commit()
            integrity(db)
        output=self.root/"backup.db"
        with self.assertRaisesRegex(ValueError,"[Dd]ecoder"):
            aria3.main(["--db",str(self.db),"audit"])
        with self.assertRaisesRegex(ValueError,"[Dd]ecoder"):
            kaggle_fast.backup_database(self.db,output)
        self.assertFalse(output.exists())

    def test_kaggle_restore_snapshot_and_no_overwrite(self):
        import kaggle_fast
        self.append(["first line","second line","third line"],"text")
        self.fit(limit_rows=1,engine="stream")
        original=digest(self.db)
        out=self.root/"working.db"
        args=["--db",str(out),"--manifest",str(self.manifest),"--replay-rate","0","--devices","cpu"]
        restore=args+["--resume-from",str(self.db)]
        self.assertEqual(kaggle_fast.main(restore)["rows"],2)
        self.assertEqual(digest(self.db),original)
        seen=digest(out)
        with self.assertRaises(SystemExit):
            kaggle_fast.main(restore)
        self.assertEqual(digest(out),seen)
        self.assertEqual(kaggle_fast.main(args)["rows"],0)

    def test_reply_at_prompt_boundary_keeps_tail_gradient(self):
        for engine in ("stream","window","reference"):
            with closing(Memory(str(self.db))) as m:
                tokens=[ASK,*("p"+str(i) for i in range(63)),REPLY,"violet",END]
                with m.batch("boundary-"+engine,0,1):
                    m.frequency.encode(tokens)
                    model=Learner(m)
                    model.engine=engine
                    seen={}
                    original=model._source_input
                    def capture(idx,surface,batch):
                        x=original(idx,surface,batch)
                        for t in ("p0","p40","p62"):
                            if idx==m.frequency.lookup(t):
                                x.retain_grad()
                                seen[t]=x
                        return x
                    model._source_input=capture
                    _,count=model.train_document(tokens,4,answer_only=True,prompt_windows=8)
                    self.assertEqual(count,2)
                    self.assertIsNone(seen["p0"].grad)
                    for t in ("p40","p62"):
                        self.assertGreater(seen[t].grad.norm().item(),0,engine)
                    model.save()

    def test_goal_only_proof_transfer_with_distractors(self):
        from benchmarks.proof_transfer import build
        from aria.cognition.evaluate import evaluate
        from aria.cognition.deliberate import deliberate
        rules,facts,cases=build(depths=(8,16),per_depth=1)
        self.append(rules,"rule_example")
        self.assertEqual(self.fit()["composition_targets"],15)
        self.append(facts,"fact")
        self.fit(semantic_only=True)
        with closing(readonly(self.db)) as db:
            self.assertEqual(evaluate(db,cases)["overall"]["correct"],len(cases))
            q=cases[1]["query"]
            self.assertEqual(Engine(db).ask(q,budget=6)["stop"],"budget")
            self.assertEqual(Engine(db).ask(dict(q,depth=3))["stop"],"unknown")
            self.assertEqual(deliberate(db,q)["answer"],cases[1]["expected"])

    def test_checked_plan_executes_dependencies_without_writes(self):
        from aria.cognition.deliberate import deliberate
        self.append([dict(subject="Demo sender",relation="packs",value="Box C"),
                     dict(subject="Box C",relation="shipped_to",value="Valley")],"fact")
        self.fit()
        plan=json.loads((Path(__file__).resolve().parents[1]/"examples/aria3_plan.json").read_text())
        before=digest(self.db)
        with closing(readonly(self.db)) as db:
            r=deliberate(db,plan)
            self.assertTrue(r["verified"])
            self.assertEqual((r["answer"],r["plan"]),("Valley",["package","destination"]))
            self.assertEqual(len(r["deliberation"]),6)
            self.assertEqual(Engine(db).ask(plan,budget=1)["stop"],"budget")
            self.assertEqual(Engine(db).ask(dict(plan,dependencies=[["package","destination"],
                  ["destination","package"]]))["stop"],"conflict")
            with self.assertRaisesRegex(ValueError,"declared dependency"):
                Engine(db).ask(dict(plan,dependencies=[]))
            plan["queries"]["package"]["subject"]="Stranger"
            blocked=Engine(db).ask(plan)
            self.assertEqual((blocked["answer"],len(blocked["steps"])),("",1))
        self.assertEqual(digest(self.db),before)

    def test_ambiguous_intermediate_plan_abstains(self):
        self.append([dict(subject="Demo sender",relation="packs",value=x)
                     for x in ("Box C","Box D")],"fact")
        self.fit()
        plan=json.loads((Path(__file__).resolve().parents[1]/"examples/aria3_plan.json").read_text())
        with closing(readonly(self.db)) as db:
            z=Engine(db).ask(plan)
            self.assertEqual((z["stop"],z["answer"]),("ambiguous",""))

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA required for joint training")
    def test_joint_cuda_resume_on_cpu(self):
        self.append([demo("A"),demo("B"),dict(type="instruction",prompt="translate",completion="bonjour"),
                     dict(type="fact",subject="reader",relation="opens",value="book")])
        r=train(self.db,self.manifest,engine="stream",weight_aware=True,devices="cuda:0",replay_rate=0)
        self.assertGreater(r["ranking_updates"],0)
        self.assertGreater(r["decoder_target_tokens"],0)
        self.assertEqual(self.fit()["rows"],0)
        self.assertEqual(with_model(self.db,"cpu",lambda m:m.info()["optimizer_steps"]),r["decoder_updates"])

    def test_fact_only_learning_changes_ranking_without_language_targets(self):
        from benchmarks.alignment import run
        results=run(self.root,3407,"cpu")["measurements"]
        self.assertEqual([r["steps"] for r in results],[0,1,4,8,16])
        self.assertTrue(all(r["language_targets"]==0 and r["evaluated"]==8 for r in results))
        self.assertGreater(results[-1]["accuracy"],results[0]["accuracy"])

    def test_old_attention_metadata_preserves_original_geometry(self):
        from aria.learning.checkpoint import load,save
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("BEGIN")
            model,sig=load(db)
            model.pop("prefix_contrast")
            model.pop("history_heads")
            save(db,model,sig,modern=True)
            db.commit()
        self.append(["First new training example."],"text")
        self.fit()
        z=with_model(self.db,"cpu",lambda m:m.info())
        self.assertEqual((z["history_heads"],z["prefix_contrast"]),(1,False))

    def test_eligible_review_beyond_display_limit(self):
        origin=self.append(["Ada lives in Rome."],"text",trust=.5)
        self.fit()
        # Adjudication uses every independent review even if the public trace
        # only displays a short list of them.
        for i in range(21):
            self.append([dict(target_stream=origin,target_byte=0,verdict="uncertain" if i<20 else "support",
                              confidence=1.,reason=str(i))],"evidence_review",source="review"+str(i))
        self.assertEqual(self.fit()["evidence_targets"],1)

    def test_first_answer_is_a_real_class_on_all_engines(self):
        from unittest.mock import patch
        import torch.nn.functional as F
        ce=F.cross_entropy
        for engine in ("reference","window","stream"):
            with self.subTest(engine=engine),closing(Memory(str(self.db))) as m:
                seen=[]
                def capture(scores,target,*args,**kw):
                    if scores.shape[-1]<128:
                        seen.extend(target.flatten().tolist())
                    return ce(scores,target,*args,**kw)
                model=Learner(m)
                model.engine=engine
                with m.batch(engine,0,1),patch.object(F,"cross_entropy",capture):
                    token="answer"+engine
                    self.assertIsNone(m.frequency.lookup(token))
                    _,n=model.train_document([ASK,"color",REPLY,token,END],8,answer_only=True)
                    self.assertEqual(n,2)
                    self.assertCountEqual(seen,[m.frequency.lookup(token),m.frequency.lookup(END)])
                    model.save()

    def test_conflicting_qa_does_not_become_language_or_replay(self):
        self.append([dict(question="What is the capital of Utopia?",answer=a,
                     subject="Utopia",relation="capital") for a in ("Dawn","Dusk")],"qa")
        stats=self.fit()
        self.assertEqual(stats["blocked_qa"],2)
        self.assertEqual(stats["decoder_target_tokens"],0)
        self.assertEqual(stats["evidence_targets"],0)
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM r6_replay").fetchone()[0],0)
            self.assertEqual(db.execute("SELECT count(*) FROM r6_assertions").fetchone()[0],2)

    def test_opaque_qa_replay_checks_its_original_assertion(self):
        self.append([dict(question="Show the destination",answer="Dawn",
                          subject="Delta",relation="station")],"qa")
        self.fit()
        self.append([dict(subject="Delta",relation="station",value="Dusk",version=4)],"fact")
        self.fit()
        with closing(readonly(self.db)) as db:
            key,raw=db.execute("SELECT key,payload FROM r6_replay").fetchone()
            self.assertFalse(rehearsal_allowed(db,tuple(json.loads(raw)),"global",key))

    def test_scoped_examples_have_distinct_replay_keys(self):
        from aria.cognition.pipeline import replay_sample,retain_replay
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("BEGIN")
            initialize(db)
            for i in range(2):
                db.execute("INSERT INTO r6_streams VALUES(?,?,?,?,?,?)",
                            (i,str(i),'digest','qa','scope'+str(i),.9))
                retain_replay(db,[("Where?","Here")],"r6:"+str(i)+":digest")
            self.assertCountEqual(replay_sample(db,'next',0,2,scoped=True),
                                  [(scope,("Where?","Here")) for scope in ("scope0","scope1")])

    def test_inverse_search_not_lost_to_observed_distractors(self):
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("BEGIN")
            initialize(db)
            g=Graph(db)
            for i in range(144):
                g.add("s"+str(i),"holds","B",stream="s",byte=i,
                      status="observed" if 0<i<143 else "verified")
            z=Engine(db).ask(dict(subject="B",relation="holds",direction="inverse"),budget=4096)
            self.assertCountEqual(z["answer"].split("; "),["s0","s143"])

    def test_lesson_only_batch_rehearses_without_counting_evidence_twice(self):
        self.append([dict(question="shape",answer="round",semantic=False)],"qa")
        self.append([dict(subject="n",label="joy",text="Wonderful",intensity=.65)],"emotion")
        stats=train(self.db,self.manifest,devices="cpu",replay_rate=1.)
        self.assertEqual((stats["replayed_records"],stats["validated_lessons"]),(1,1))
        self.assertEqual(stats["evidence_targets"],1)

    def test_zero_intensity_and_evidence_weight(self):
        self.append([dict(subject="A",label="joy",text="neutral",intensity=0)],"emotion")
        z=self.fit()
        self.assertEqual((z["evidence_targets"],z["validated_lessons"]),(0,0))
        self.append([dict(subject="B",label="joy",text=t,intensity=v)
                     for t,v in (("today",.1),("again",.9))],"emotion")
        z=self.fit()
        self.assertEqual((z["evidence_targets"],z["validated_lessons"]),(1,2))
        with closing(readonly(self.db)) as db:
            self.assertEqual(Graph(db).resolve("A","emotion_state")["stop"],"unknown")
            self.assertAlmostEqual(db.execute("SELECT weight FROM r6_supervision WHERE kind='assertion'").fetchone()[0],.9*.95)

    def test_duplicate_demonstration_no_second_rank_update(self):
        self.append([demo("A"),demo("B")])
        self.assertEqual(self.fit()["composition_targets"],1)
        self.append([demo("A")])
        z=self.fit()
        self.assertEqual((z["composition_targets"],z["validated_lessons"]),(0,0))

    def test_shared_prefix_correction_includes_boundary(self):
        from benchmarks.answer_learning import later_word
        z=later_word(self.root,4073,"cpu")
        self.assertLess(z["before"]["margin"],0)
        self.assertGreater(z["after"]["margin"],0)
        self.assertEqual(z["after"]["answer"],"New Port")
        self.assertEqual(z["after"]["stop"],"boundary")

    def test_resume_head_count_mismatch_is_rejected_before_writes(self):
        import kaggle_fast
        self.append(["Hello there."],"text")
        original=digest(self.db)
        with self.assertRaises(SystemExit):
            kaggle_fast.main(["--manifest",str(self.manifest),"--db",str(self.db),
                              "--devices","cpu","--history-heads","1"])
        self.assertEqual(digest(self.db),original)

    def test_role_conflict_after_first_64_rules_blocks_pooling(self):
        from aria.cognition.supervision import active_chains,relation_peers
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("BEGIN")
            initialize(db)
            def add(index,left,right,head):
                raw=json.dumps(dict(head=["$0",head,"$2"],
                               body=[["$0",left,"$1"],["$1",right,"$2"]]))
                db.execute("INSERT INTO r6_rules VALUES(?,?,?,?,?,?,?,?,?)",
                           (index,"global",str(index),raw,"accepted",2,0,.95,"induced"))
                db.execute("INSERT INTO r6_supervision VALUES(?,?,?,?,?,?)",
                           ("s",0,"rule",str(index),raw,.95))
            for i,r in enumerate(("a","b")):
                add(i*2+1,r,"x","first")
                add(i*2+2,r,"y","second")
            for i in range(5,66):
                add(i,"d"+str(i),"extra","none")
            self.assertEqual(relation_peers(active_chains(db,"global"),focus={"a"}),{"a":["a","b"]})
            add(66,"b","x","different")
            self.assertEqual(relation_peers(active_chains(db,"global"),focus={"a"}),{})

    def test_validated_change_can_extend_a_previously_complete_answer(self):
        from benchmarks.response_transfer import correction
        z=correction(self.root,947,"cpu","West","West Point")
        self.assertEqual(z["lessons"],1)
        self.assertTrue(z["exact"],z)

    def test_rehearsal_handles_divergence_after_first_token(self):
        from aria.learning.joint import rehearse_answers
        rows=[("destination one","New Harbor"),("destination two","New Cross")]
        self.append([dict(question=q,answer=a,semantic=False) for q,a in rows],"qa")
        self.fit()
        with closing(Memory(str(self.db))) as m:
            model=Learner(m)
            before=model.optimizer_steps
            self.assertEqual(rehearse_answers(model,[],[rows[0],(rows[0][0],rows[1][1])]),0)
            self.assertEqual(model.optimizer_steps,before)
            steps=rehearse_answers(model,rows[:1],rows[1:])
            self.assertGreater(steps,0)
            self.assertEqual(model.optimizer_steps,before+steps)

    def test_controlled_engine_report_matches_actual_model_and_replay(self):
        from benchmarks.compare_training import run
        self.append(["north route","east lane","south route","west lane"],"text")
        hold=self.root/"holdout.txt"
        hold.write_text("south lane\n",encoding="utf8")
        result=run(self.manifest,hold,engines=["stream"],devices="cpu",rows=4,
                   batch_rows=2,replay_rate=.5)[0]
        self.assertEqual((result["batch_rows"],result["history_heads"],result["replay_rate"]),(2,4,.5))
        self.assertEqual(result["training"]["replayed_records"],1)

    def test_emotion_contrast_uses_distinct_verified_annotations(self):
        self.append([dict(subject="A",text="bright",label="joy"),
                     dict(subject="B",text="uneasy",label="fear")],"emotion")
        self.append([dict(subject="C",text="unknown",label="joy"),
                     dict(subject="D",text="unknown",label="fear")],"emotion")
        self.fit()
        with closing(readonly(self.db)) as db:
            self.assertEqual(db.execute("SELECT sum(count) FROM r6_metrics WHERE kind='emotion_contrast_updates'").fetchone()[0],1)
