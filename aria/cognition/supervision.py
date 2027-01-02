"""Build joint targets from the *post-ingest* view inside the cursor transaction."""
from collections import defaultdict
import json
from .graph import Graph, name, normalize
from .rules import RuleBank, _fits, variable
from .schema import js, metric
from .query import Engine


def signed_chain(program):
    """Only simple variable chains. Never silently discard side conditions."""
    if "body" not in program:
        return None
    a, head, z = program["head"]
    if a == z or not variable(a) or not variable(z):
        return None
    remaining = list(program["body"])
    seen, steps = {a}, []
    while remaining:
        options = [(i,r,y if x==a else x,1 if x==a else -1)
                   for i,(x,r,y) in enumerate(remaining) if a in (x,y)]
        if len(options) != 1:
            return None
        i,r,a,d = options[0]
        if not variable(a) or a in seen:
            return None
        seen.add(a)
        remaining.pop(i)
        steps.append((r,d))
    return (tuple(steps), head) if a == z else None


def _active_weak(g, scope, s, p, o, explicit):
    """Weak examples are kept distinct from verified facts, even after review."""
    db = g.db
    rows = db.execute("""SELECT id,source,object,negative,trust,weight
        FROM r6_assertions WHERE scope=? AND subject=? AND predicate=?
        AND status='observed' AND version IS NULL AND valid_from IS NULL
        AND valid_to IS NULL AND qualifiers='{}'""",(scope,s,p)).fetchall()
    if any((v==o and neg) for _,_,v,neg,_,_ in rows):
        return 0.
    if len({v for _,_,v,neg,_,_ in rows if not neg})>1 and db.execute(
            "SELECT cardinality FROM r6_predicates WHERE id=?",(p,)).fetchone()==("one",):
        return 0.
    votes = [dict(id=i,source=src,weight=w,trust=t) for i,src,v,neg,t,w in rows
             if v==o and not neg and t*w>0]
    g._review_weights(votes)
    if not votes or any(x.get("review_conflict") for x in votes):
        return 0.
    reviewed = any(x.get("strongest_review",0.)>=.65 for x in votes)
    if not (explicit or reviewed or len({x["source"] for x in votes})>=2):
        return 0.
    return max(x["trust"]*x["weight"] for x in votes)*(.5 if reviewed else .25)


class JointTargets:
    def __init__(self, db, scope, stream, source, trust):
        self.db,self.scope,self.stream,self.source,self.trust = db,scope,stream,source,trust
        self.g = Graph(db)
        self.explicit, self.families, self.seq = set(),set(),set()
        self.facts, self.paths, self.lessons, self.feedback = [],[],[],[]
        self.known = defaultdict(set)
        self.corrections = set()
        self.emotion = {}
        self.annotations = []
        self.qa = {}
        self.references = defaultdict(set)
        self.blocked = set()
        self.skipped = 0

    def note(self, kind, val, byte):
        if kind=="qa" and val.get("semantic",True):
            self.qa[byte]=(val["question"],val["answer"])
            if val.get("subject") and val.get("relation"):
                self.explicit.add(byte)
        elif kind=="emotion" and val.get("text","").strip() and val.get("intensity",1)>0:
            self.emotion[byte]=val["text"].strip()
        elif kind=="rule_example":
            # RuleBank keeps the original demonstration for provenance.
            # A duplicate must not reinforce its rule again after a restart.
            if self.db.execute("""SELECT 1 FROM r6_examples e JOIN r6_rule_unique_examples u
                    ON u.scope=e.scope AND u.family=e.family AND u.first_id=e.id
                    WHERE e.stream=? AND e.byte=? AND e.scope=?""",
                    (self.stream,byte,self.scope)).fetchone():
                self.families.add(name(val["family"]))
        elif kind=="rule":
            self.families.add(name(val["family"]))
        elif kind=="sequence_example":
            self.seq.add(name(val["family"]))
        elif kind=="feedback" and self.trust>=.8 and str(val.get("expected") or "").strip():
            fid=self.db.execute("SELECT last_insert_rowid()").fetchone()[0]
            self.db.execute("INSERT INTO r6_feedback_origins VALUES(?,?,?,?,?,?)",
                (fid,self.scope,normalize(str(val["expected"])),self.source,self.stream,byte))
            self.feedback.append(fid)

    def collect(self, start, end):
        db,scope,g = self.db,self.scope,self.g
        changes = db.execute("""SELECT id FROM r6_assertions WHERE stream=? AND byte>=? AND byte<?
            UNION SELECT assertion FROM r6_evidence_reviews WHERE stream=? AND byte>=? AND byte<?""",
            (self.stream,start,end)*2).fetchall()
        strongest, cache, votes = {}, {}, {}
        for (i,) in changes:
            s,p,o,neg,status,b,qual,until,since,version,origin = db.execute(
                """SELECT subject,predicate,object,negative,status,byte,qualifiers,valid_to,
                   valid_from,version,stream FROM r6_assertions WHERE id=? AND scope=?""",(i,scope)).fetchone()
            if origin==self.stream and b in self.qa:
                from .pipeline import assertion_current
                qa=self.qa[b]
                if assertion_current(g,scope,i):
                    self.references[qa].add(i)
                else:
                    self.blocked.add(qa)
            # A time-specific or qualified statement cannot teach an unconditional answer.
            if neg or qual!="{}" or until is not None or since is not None:
                continue
            s,o=g.canonical(s,scope),g.canonical(o,scope)
            subject, value = g.entity(s)[1],g.entity(o)[1]
            relation = db.execute("SELECT key FROM r6_predicates WHERE id=?",(p,)).fetchone()[0]
            if (s,p) not in cache:
                cache[s,p] = resolved = g.resolve_ids(s,p,scope,full_evidence=True)
                if resolved["stop"]=="supported":
                    votes.update((v["id"],v) for v in resolved["trace"])
                    self.known[subject,relation].update(g.entity(k)[1] for k in resolved["values"])
            z=cache[s,p]
            if status=="verified":
                if z["stop"]!="supported":
                    continue
                vote = votes.get(i)
                if vote is None:
                    continue
                score = vote["weight"]*vote["trust"]
            elif status=="observed" and version is None and z["stop"]=="unknown" and not z["trace"]:
                score = _active_weak(g,scope,s,p,o,origin==self.stream and b in self.explicit)
                if score:
                    self.known[subject,relation].update(x[0] for x in db.execute(
                        """SELECT DISTINCT n.label FROM r6_assertions a JOIN r6_nodes n ON n.id=a.object
                        WHERE a.scope=? AND a.subject=? AND a.predicate=? AND a.negative=0""",(scope,s,p)))
            else:
                continue
            if score<=0:
                continue
            # Different utterances may share a subject and label. Deduplicate
            # the semantic triple without losing the distinct language lessons.
            if status=="verified" and origin==self.stream and b in self.emotion:
                annotation=("emotion: "+self.emotion[b],value)
                self.lessons.append(annotation)
                self.annotations.append(annotation)
            key=s,p,o
            if key not in strongest or score>strongest[key][0]:
                strongest[key]=(score,i,status,subject,relation,value)
        for score,i,status,subject,relation,value in strongest.values():
            self.facts.append((subject,relation,value,score))
            db.execute("INSERT INTO r6_supervision VALUES(?,?,?,?,?,?)",
                       (self.stream,start,"assertion",str(i),status,score))
        self._rules(start,end)
        self._corrections(start)
        for k,n in (("evidence_targets",len(self.facts)),("composition_targets",len(self.paths)),
                    ("validated_lessons",len(self.lessons))):
            if n:
                metric(db,self.stream,k,n)

    def allowed_records(self,records):
        if not self.blocked:return records
        kept=[r for r in records if r not in self.blocked]
        self.skipped=len(records)-len(kept)
        if self.skipped:metric(self.db,self.stream,"blocked_qa",self.skipped)
        return kept

    def _rules(self,start,end):
        db,scope=self.db,self.scope
        # Queue only unique demonstrations from joint batches. The first positive
        # may predate acceptance by many commits or an intervening restart.
        if self.families:
            db.execute("""INSERT OR IGNORE INTO r6_pending_lessons
                SELECT e.scope,'rule_example',e.family,e.id FROM r6_examples e
                JOIN r6_rule_unique_examples u ON u.scope=e.scope AND u.family=e.family
                   AND u.first_id=e.id WHERE e.scope=? AND e.stream=? AND e.byte>=?
                   AND e.byte<? AND e.positive=1""",(scope,self.stream,start,end))
        for family in sorted(self.families):
            active=RuleBank(self.g).active(family,scope)
            for rid,program,confidence in active:
                chain=signed_chain(program)
                if chain:
                    self.paths.append((*chain,confidence))
                    db.execute("INSERT INTO r6_supervision VALUES(?,?,?,?,?,?)",
                               (self.stream,start,"rule",str(rid),js(program),confidence))
            if not active:
                continue
            rows=db.execute("""SELECT e.id,e.payload FROM r6_pending_lessons q
                JOIN r6_examples e ON q.example=e.id
                WHERE q.scope=? AND q.family=? AND q.kind='rule_example' ORDER BY q.example""",
                (scope,family)).fetchall()
            for example,raw in rows:
                previous=len(self.lessons)
                ex=json.loads(raw)
                valid=[(p,w) for _,p,w in active if _fits(p,ex)]
                if "inputs" in ex and valid:
                    if RuleBank(self.g).operate(family,ex["inputs"],scope)==ex["output"]:
                        self.lessons.append((family+" "+" ".join(ex["inputs"]),ex["output"]))
                elif any(signed_chain(p) for p,w in valid):
                    # Local demonstrations condition the answer on their premises.
                    # Do not publish hypothetical entities as persistent graph facts.
                    s,r,o=ex["output"]
                    prompt=" . ".join(" ".join(t) for t in ex["premises"])
                    self.lessons.append((prompt+" . "+s+" "+r+" ?",o))
                if len(self.lessons)>previous:
                    self._consume_lesson("rule_example",family,example,start)
        if self.seq:
            from .reasoning_ext import sequence_answer
            db.execute("""CREATE INDEX IF NOT EXISTS r6_sequence_by_demo
                ON r6_sequence_examples(scope,family,prefix,next_value,positive,id)""")
            db.execute("""INSERT OR IGNORE INTO r6_pending_lessons
                SELECT e.scope,'sequence_example',e.family,e.id FROM r6_sequence_examples e
                WHERE e.scope=? AND e.stream=? AND e.byte>=? AND e.byte<? AND e.positive=1
                  AND NOT EXISTS (SELECT 1 FROM r6_sequence_examples old
                    WHERE old.scope=e.scope AND old.family=e.family AND old.prefix=e.prefix
                      AND old.next_value=e.next_value AND old.positive=1 AND old.id<e.id)""",
                (scope,self.stream,start,end))
            for family in sorted(self.seq):
                if not db.execute("""SELECT 1 FROM r6_sequence_models WHERE scope=?
                        AND family=? AND status='accepted' LIMIT 1""",(scope,family)).fetchone():
                    continue
                rows=db.execute("""SELECT e.id,e.prefix,e.next_value FROM r6_pending_lessons q
                    JOIN r6_sequence_examples e ON e.id=q.example
                    WHERE q.scope=? AND q.family=? AND q.kind='sequence_example'
                    ORDER BY q.example""",(scope,family)).fetchall()
                for example,raw,nxt in rows:
                    xs=json.loads(raw)
                    z=sequence_answer(xs,db=db,family=family,scope=scope)
                    if z["stop"]=="supported" and z["answer"]==nxt:
                        self.lessons.append((family+" "+" ".join(xs),nxt))
                        self._consume_lesson("sequence_example",family,example,start)

    def _consume_lesson(self,kind,family,example,start):
        self.db.execute("DELETE FROM r6_pending_lessons WHERE scope=? AND kind=? AND family=? AND example=?",
                        (self.scope,kind,family,example))
        self.db.execute("INSERT INTO r6_supervision VALUES(?,?,?,?,?,?)",
                        (self.stream,start,kind,str(example),family,1.))

    def _corrections(self,start):
        # Feedback can arrive before the supporting source, including on the
        # other side of a checkpoint. Only recheck candidates for new targets.
        pending=set(self.feedback)
        if self.facts and self.db.execute("SELECT 1 FROM r6_feedback_origins WHERE scope=? LIMIT 1",
                                          (self.scope,)).fetchone():
            for target in {normalize(row[2]) for row in self.facts}:
                pending.update(row[0] for row in self.db.execute(
                    "SELECT p.feedback FROM r6_feedback_origins p JOIN r6_feedback f ON f.id=p.feedback WHERE p.scope=? AND p.target=? AND f.completed=0",
                    (self.scope,target)))
        if not pending:
            return
        engine=Engine(self.db)
        for fid in sorted(pending):
            row=self.db.execute("""SELECT f.query,f.expected,p.source FROM r6_feedback f
                                JOIN r6_feedback_origins p ON p.feedback=f.id AND p.scope=f.scope
                                WHERE f.id=? AND f.scope=? AND f.completed=0""",
                                (fid,self.scope)).fetchone()
            if not row or not all(x and x.strip() for x in row):
                continue
            q,a,reviewer=row
            parsed=engine.parse(q,self.scope)
            if (not parsed or len(parsed.get("path",[]))!=1 or parsed.get("prior") or
                parsed.get("check") is not None or parsed.get("direction","forward")!="forward"):
                continue
            z=self.g.resolve(parsed["subject"],parsed["path"][0],self.scope,full_evidence=True)
            if z["stop"]!="supported" or len(z["values"])!=1 or normalize(a)!=normalize(z["answer"]):
                continue
            independent=[x for x in z["trace"] if x["source"]!=reviewer and
                         x["qualifiers"]=="{}" and x["valid_to"] is None and x["valid_from"] is None
                         and x["weight"]*x["trust"]>=.5]
            if not independent:
                continue
            target=z["answer"]
            if (q,target) not in self.corrections:
                self.lessons.append((q,target))
                self.corrections.add((q,target))
            self.references[q,target].update(x["id"] for x in independent)
            self.db.execute("UPDATE r6_feedback SET completed=1 WHERE id=?",(fid,))
            self.db.execute("""INSERT INTO r6_supervision VALUES(?,?,?,?,?,?)""",
               (self.stream,start,"feedback",str(fid),js([x["id"] for x in independent]),z["confidence"]))
            metric(self.db,self.stream,"validated_corrections")

    def optimize(self, model):
        if not (self.facts or self.paths):
            return 0
        import torch
        from ..reasoning.modern_objective import register_labels,modern_fact_objective,composition_objective
        path_examples=list(dict.fromkeys(self.paths))
        peers={}
        if path_examples:
            # Use every active rule to detect agreement and disagreement.
            # Rotate only the extra examples used for gradient computation.
            inventory=active_chains(self.db,self.scope)
            existing=set(path_examples)
            pool=list(dict.fromkeys(c for c in inventory if c not in existing))
            if len(pool)>64:
                start=model.optimizer_steps % len(pool)
                pool=(pool[start:]+pool[:start])[:64]
            path_examples.extend(pool)
            focus={r for path,_,_ in path_examples for r,_ in path}
            peers=relation_peers(inventory,focus=focus)
        labels=[x for row in self.facts for x in row[:3]]
        for path,h,w in path_examples:
            labels.extend([h,*[r for r,d in path]])
        register_labels(model,labels)
        model.optimizer.zero_grad(set_to_none=True)
        # Bound the contrast matrix even for very large manifest batches.
        chunks=(len(self.facts)+255)//256
        for i in range(0,len(self.facts),256):
            loss=modern_fact_objective(model,self.facts[i:i+256],singleton=True,known=self.known)
            if loss is not None:
                (.1*loss/chunks).backward()
        if self.paths:
            (.1*composition_objective(model,path_examples,peers=peers)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        model.optimizer.step()
        model.optimizer_steps+=1
        # One shared minibatch step can be too weak relative to the many
        # language updates. Refit the small recurrent projection on active
        # demonstrations, without another full-vocabulary Adam allocation.
        steps=1
        if self.paths:
            for _ in range(min(23,3*len(self.paths))):
                model.optimizer.zero_grad(set_to_none=True)
                loss=composition_objective(model,path_examples,fixed_labels=True,peers=peers)
                if float(loss.detach())<.1:
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                model.optimizer.step()
                model.optimizer_steps+=1
                steps+=1
        metric(self.db,self.stream,"ranking_updates",steps)
        return steps

def active_chains(db,scope):
    """Only currently accepted programs that participated in joint learning."""
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='r6_supervision'").fetchone():
        return []
    rows=db.execute("""SELECT r.program,r.confidence FROM r6_rules r
        WHERE r.scope=? AND r.status='accepted' AND EXISTS (
           SELECT 1 FROM r6_supervision s WHERE s.kind='rule'
           AND s.reference=CAST(r.id AS TEXT) AND s.context=r.program)
        ORDER BY r.confidence DESC,r.id""",(scope,))
    result=[]
    for raw,confidence in rows:
        chain=signed_chain(json.loads(raw))
        if chain:
            result.append((*chain,confidence))
    return result


def relation_peers(examples,*,focus=None):
    """Find substitutable roles from shared, compatible program contexts.

    This is a neural feature only. It neither merges graph nodes nor asserts a
    new rule. A disagreement blocks pooling, even if other contexts match.
    """
    profiles=defaultdict(lambda:defaultdict(set))
    for path,head,confidence in examples:
        if len(path)<2 or confidence<.5:
            continue
        for i,(rel,sign) in enumerate(path):
            key=path[:i]+((None,sign),)+path[i+1:]
            profiles[rel][key].add(head)
    contexts=defaultdict(set)
    for r,signature in profiles.items():
        for key in signature:
            contexts[key].add(r)
    peers={}
    for r,signature in profiles.items():
        if len(signature)<2 or (focus is not None and r not in focus):
            continue
        matches=[r]
        candidates={other for k in signature for other in contexts[k]}
        for other in candidates:
            if other==r:
                continue
            second=profiles[other]
            shared=signature.keys() & second.keys()
            if len(shared)<2 or not all(signature[k]==second[k] and len(second[k])==1 for k in shared):
                continue
            if len({next(iter(signature[k])) for k in shared})>=2:
                matches.append(other)
        if len(matches)>1:
            peers[r]=sorted(matches)
    return peers
