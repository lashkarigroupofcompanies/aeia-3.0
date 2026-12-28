"""One-hop evidence estimates. No changes to proof rules or stored truth labels."""
import math
import re
from collections import defaultdict
from .graph import normalize
from ..reasoning.language import Fact, entity


def templates(db, scope):
    """Induce S ... O spans from annotated examples, including old checkpoints."""
    examples = defaultdict(lambda: defaultdict(set))
    rows = db.execute("""SELECT s.label,p.key,o.label,a.excerpt
        FROM r6_assertions a JOIN r6_nodes s ON s.id=a.subject
        JOIN r6_nodes o ON o.id=a.object JOIN r6_predicates p ON p.id=a.predicate
        WHERE a.scope=? AND a.status='verified' AND a.negative=0
        AND a.excerpt<>'' AND a.qualifiers='{}' AND a.valid_from IS NULL
        AND a.valid_to IS NULL AND a.version IS NULL
        AND s.kind='entity' AND o.kind='entity'
        AND NOT EXISTS (SELECT 1 FROM r6_evidence_reviews r WHERE r.assertion=a.id
                        AND r.verdict='contradict')""", (scope,))
    for s,p,o,raw in rows:
        line = " ".join(raw.strip().rstrip(".").casefold().split())
        left,right = normalize(s)+" ", " "+normalize(o)
        if not line.startswith(left) or not line.endswith(right):
            continue
        middle = line[len(left):-len(right)]
        if re.fullmatch(r"[\w'-]+(?: [\w'-]+)*",middle) and not re.search(
                r"\b(?:not|never|no|maybe|might|if|without|cannot)\b",middle):
            examples[middle][p].add(normalize(s))
    return {m:(p,len(ss)) for m,group in examples.items() if len(group)==1
            for p,ss in group.items() if len(ss)>1}


def learned_spans(line, patterns, scope):
    if not patterns:
        return
    for raw in re.split(r"(?<=[.!?])\s+",line.strip()):
        if "?" in raw:
            continue
        parts=raw.rstrip(".").split()
        hits=[]
        for i in range(1,min(len(parts)-1,5)):
            for j in range(max(i+1,len(parts)-4),len(parts)):
                pattern=" ".join(parts[i:j]).casefold()
                if pattern not in patterns:
                    continue
                s,o=" ".join(parts[:i])," ".join(parts[j:])
                p,n=patterns[pattern]
                if entity(s) and entity(o):
                    hits.append((Fact(s,p,o,False,False,raw,scope),n))
        if len(hits)==1:
            yield hits[0]


def observations(line,scope,patterns):
    from ..reasoning.language import extract
    seen=set()
    for f in extract(line,scope):
        seen.add(f.text)
        yield f,0
    for f,n in learned_spans(line,patterns,scope):
        if f.text not in seen:
            yield f,n


def source_posterior(db,scope,source,prior,exclude):
    # Fractional Beta update from the latest independent review per reviewer.
    good,total=prior,1.0
    for verdict,score in db.execute("""SELECT verdict,score FROM r6_evidence_reviews
        WHERE id IN (SELECT max(r.id) FROM r6_evidence_reviews r
        JOIN r6_assertions a ON a.id=r.assertion
        WHERE a.scope=? AND a.source=? GROUP BY r.assertion,r.reviewer)""",
        (scope,source)):
        if verdict in ('support','contradict'):
            total+=score
            if verdict=='support':
                good+=score
    # Estimate source reliability on OTHER subjects. An agreeing source
    # counts once per claim. Only functional relations supply negative votes.
    # This is agreement, not independent ground truth.
    rows=db.execute("""SELECT a.subject,a.predicate,a.object,b.source,
        max(b.object=a.object),p.cardinality
        FROM r6_assertions a JOIN r6_assertions b
        ON a.scope=b.scope AND a.subject=b.subject AND a.predicate=b.predicate
        JOIN r6_predicates p ON a.predicate=p.id
        WHERE a.scope=? AND a.source=? AND a.source<>b.source AND a.subject<>?
        AND a.negative=0 AND b.negative=0 AND a.status IN ('verified','observed')
        AND b.status IN ('verified','observed') AND a.qualifiers='{}' AND b.qualifiers='{}'
        AND a.version IS NULL AND b.version IS NULL AND a.valid_from IS NULL
        AND b.valid_from IS NULL AND a.valid_to IS NULL AND b.valid_to IS NULL
        AND NOT EXISTS (SELECT 1 FROM r6_evidence_reviews r
            WHERE r.assertion IN (a.id,b.id) AND r.verdict='contradict')
        GROUP BY a.subject,a.predicate,a.object,b.source""",(scope,source,exclude))
    for _,_,_,_,agrees,card in rows:
        if agrees or card=='one':
            total+=1
            good+=agrees
    return good/total


def tentative(engine,q,scope,budget):
    """Natural language only by default. No promotion to a verified proof."""
    g,db=engine.g,engine.db
    if isinstance(q,str):
        route=engine.parse(q,scope)
        if not route:
            return
    else:
        if set(q)-{'subject','relation','path'}:
            return
        route=q
    path=route.get('path') or [route.get('relation')]
    if (len(path)!=1 or route.get('prior') or route.get('check') is not None
            or route.get('direction','forward')!='forward'):
        return
    x=route.get('subject')
    if not isinstance(x,str):
        return
    p=g.pred_id(path[0])
    if p is None:
        return
    s=g.locate(x,scope)
    if s is None:
        key=normalize(x)
        if db.execute("SELECT 1 FROM r6_aliases WHERE scope=? AND alias=?",(scope,key)).fetchone():
            return
        core=key.removeprefix('the ').removesuffix(' itself')
        variants={core,'the '+core,core+' itself','the '+core+' itself'}
        ids={g.locate(v,scope) for v in variants if v}-{None}
        if len(ids)!=1:
            return
        s=ids.pop()
    ids=g.equivalents(s,scope)
    marks=','.join('?' for _ in ids)
    rows=db.execute(f"""SELECT id,object,negative,trust,weight,status,source,
          version,valid_from,valid_to,qualifiers FROM r6_assertions
          WHERE scope=? AND subject IN ({marks}) AND predicate=? LIMIT ?""",
          (scope,*ids,p,budget+1)).fetchall()
    if not rows or len(rows)>budget:
        return
    by_object=defaultdict(dict)
    trace=[]
    sources={}
    for i,o,neg,t,w,status,src,version,start,end,qual in rows:
        if (status!='observed' or neg or qual!='{}' or
                any(v is not None for v in (version,start,end))):
            return
        reviews=db.execute("""SELECT verdict,score FROM r6_evidence_reviews
            WHERE id IN (SELECT max(id) FROM r6_evidence_reviews
            WHERE assertion=? GROUP BY reviewer)""",(i,)).fetchall()
        if any(v=='contradict' and k>0 for v,k in reviews):
            return
        if (src,t) not in sources:
            sources[src,t]=source_posterior(db,scope,src,t,s)
        learned=sources[src,t]
        supports=[k for v,k in reviews if v=='support']
        weight=(w+sum(supports))/(1+sum(supports))
        score=learned*weight if t>0 and w>0 else 0
        if score<=0:continue
        o=g.canonical(o,scope)
        votes=by_object[o]
        votes[src]=max(score,votes.get(src,0))
        trace.append(dict(id=i,source=src,object=o,trust=learned,weight=weight,status=status))
    if not by_object:return
    ranked=sorted(((1-math.prod(1-u for u in votes.values()),o)
                   for o,votes in by_object.items()),reverse=True)
    score,winner=ranked[0]
    if score<=0:
        return
    # Competing claims require independent corroboration and a unique leader.
    ambiguous=len(ranked)>1 and (len(by_object[winner])==1 or
        len(by_object[winner])<=max(len(by_object[o]) for _,o in ranked[1:]) or
        score<=ranked[1][0])
    return dict(answer='' if ambiguous else g.entity(winner)[1],
                stop='ambiguous' if ambiguous else 'tentative',
                verification='observed',method='adaptive evidence',
                confidence=0 if ambiguous else score/sum([1]+[v for v,_ in ranked[1:]]),
                independent_sources=len(by_object[winner]),trace=trace[:20])
