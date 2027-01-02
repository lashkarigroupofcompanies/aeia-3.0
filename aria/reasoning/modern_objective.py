"""Evidence and path learning on the same GRU, embeddings and query projection."""
from collections import defaultdict
import torch
from torch.nn import functional as F
from ..learning import tokenize


def register_labels(model, labels):
    """Register auxiliary vocabulary only after causal language prediction."""
    registry = model.memory.frequency
    tokens = dict.fromkeys(t for x in labels for t in tokenize(x))
    if tokens:
        ids = registry.encode(list(tokens))
        model.last_id = max(model.last_id, max(ids))
        model.ensure_capacity(model.last_id)


def _vectors(model, labels):
    registry = model.memory.frequency
    sequences = {}
    for x in dict.fromkeys(labels):
        ids = tuple(registry.lookup(t) for t in tokenize(x))
        if ids and all(isinstance(i, int) and i > 0 for i in ids):
            sequences[x] = ids
    if not sequences:
        return {}
    weight = model.words.weight
    # Pool labels in one embedding operation. No per-pair device writes.
    flat, offsets = [], []
    for ids in sequences.values():
        offsets.append(len(flat))
        flat.extend(ids)
    ids = torch.tensor(flat, device=weight.device)
    starts = torch.tensor(offsets, device=weight.device)
    vectors = F.embedding_bag(ids, weight, starts, mode="mean")
    return dict(zip(sequences, vectors.unbind()))


def _contrast(model, facts, *, reduction=True, singleton=False, known=None):
    triples = {}
    for row in facts:
        s, p, v = row[:3]
        if not all(isinstance(x, str) and x.strip() for x in (s,p,v)):
            continue
        w = float(row[3]) if len(row) > 3 else 1.
        if not 0 < w <= 1:
            continue
        triples[s,p,v] = max(w, triples.get((s,p,v), 0.))
    vectors = _vectors(model, (x for t in triples for x in t))
    rows = [t for t in triples if all(x in vectors for x in t)]
    if not rows:
        return None, 0, 0
    values = list(dict.fromkeys(t[2] for t in rows))
    index = {v:i for i,v in enumerate(values)}
    positive = defaultdict(set)
    for s,p,v in rows:
        positive[s,p].add(index[v])
    if known:
        for key, answers in known.items():
            positive[key].update(index[x] for x in answers if x in index)
    embedding = torch.stack([vectors[v] for v in values])
    queries = model.blocks[0].query(torch.stack([vectors[s]+vectors[p] for s,p,_ in rows]))
    scores = F.normalize(queries, dim=-1) @ F.normalize(embedding, dim=-1).T
    dev = scores.device
    # Mask *every* other valid answer even if it came from another subject.
    forbidden = [(i,j) for i,(s,p,v) in enumerate(rows)
                 for j in positive[s,p] if j != index[v]]
    if forbidden:
        coords = torch.tensor(forbidden, device=dev).T
        scores = scores.index_put(tuple(coords), scores.new_full((len(forbidden),), -torch.inf))
    target = torch.tensor([index[t[2]] for t in rows], device=dev)
    informative = [i for i,(s,p,_) in enumerate(rows) if len(positive[s,p]) < len(values)]
    if not reduction:
        if not informative:
            return None, 0, len(rows)
        pos = scores.gather(1, target[:,None]).squeeze(1)
        hard = scores.scatter(1, target[:,None], -torch.inf).amax(1)
        correct = (pos > hard)[informative].sum().item()
        return correct, len(informative), len(rows)
    weights = scores.new_tensor([triples[t] for t in rows])
    pos = scores.gather(1, target[:,None]).squeeze(1)
    parts = []
    if informative:
        hard = scores.scatter(1, target[:,None], -torch.inf).amax(1)
        ce = F.cross_entropy(scores * 6, target, reduction="none")
        parts.append(((ce + F.relu(.15 + hard - pos))*weights)[informative].mean())
    if singleton:
        # A positive alignment signal also exists when no safe negative exists.
        parts.append(.25*((1-pos)*weights).mean())
    return (sum(parts) if parts else None), len(informative), len(rows)


def modern_fact_objective(model, facts, *, singleton=False, known=None):
    if not model.modern:
        return None
    return _contrast(model, facts, singleton=singleton, known=known)[0]


@torch.inference_mode()
def rank_accuracy(model, facts):
    if not model.modern:
        raise ValueError("Modern checkpoint required")
    facts = list(facts)
    correct, n, covered = _contrast(model, facts, reduction=False)
    return dict(evaluated=n, accuracy=correct/n if n else None,
                oov_or_missing=len(facts)-covered)


def _path_matrix(model, paths, heads, *, fixed_labels=False, peers=None):
    """Ordered signed edges -> relation scores, independent of entity IDs."""
    labels = [r for path in paths for r,sign in path] + list(heads)
    if peers:
        labels.extend(y for x in list(labels) for y in peers.get(x,()))
    vec = _vectors(model, labels)
    if fixed_labels:
        vec = {k:v.detach() for k,v in vec.items()}
    if any(label not in vec for label in labels):
        return None
    role = dict(vec)
    for label in vec:
        if peers and label in peers and all(r in vec for r in peers[label]):
            pooled = torch.stack([vec[r] for r in peers[label]]).mean(0)
            role[label] = .2*vec[label] + .8*pooled
    block = model.blocks[0]
    rows = []
    for path in paths:
        if not path or any(sign not in (-1,1) for _,sign in path):
            raise ValueError("Empty path or invalid orientation")
        rows.append(torch.stack([role[r]*sign for r,sign in path]))
    packed = torch.nn.utils.rnn.pad_sequence(rows)
    hidden, _ = block._sequence_view(packed)
    last = hidden[torch.tensor([len(p)-1 for p in paths], device=hidden.device),
                  torch.arange(len(paths), device=hidden.device)]
    query = F.normalize(block.query(last), dim=-1)
    if packed.size(0)>1:
        # Antisymmetric adjacent-edge features distinguish (a,b) from (b,a).
        # Zero padding contributes nothing to either product.
        transformed = block.query(packed)
        ordered = (transformed[:-1]*packed[1:] - transformed[1:]*packed[:-1]).sum(0)
        query = F.normalize(query + F.normalize(ordered,dim=-1),dim=-1)
    targets = F.normalize(torch.stack([vec[h] for h in heads]), dim=-1)
    return query @ targets.T


def composition_objective(model, examples, *, fixed_labels=False, peers=None):
    """Multi-positive head classification plus order contrast on signed chains."""
    if not examples:
        return None
    positives = {}
    for p,h,w in examples:
        key=tuple(p),h
        positives[key]=max(positives.get(key,0.),w)
    paths = list(dict.fromkeys(p for p,h in positives))
    heads = list(dict.fromkeys(h for p,h in positives))
    n = len(paths)
    seen=set(paths)
    for p,h in positives:
        for alt in (p[::-1], tuple((r,-d) for r,d in p)):
            if alt not in seen:
                seen.add(alt)
                paths.append(alt)
    from ..cognition.supervision import relation_peers
    matrix = _path_matrix(model, paths, heads, fixed_labels=fixed_labels,
                          peers=relation_peers(examples) if peers is None else peers)
    if matrix is None:
        raise ValueError("Unregistered composition labels")
    flags = matrix.new_tensor([[positives.get((p,h),0.) for h in heads] for p in paths])
    # Each path and each head can have several valid partners. Average over
    # valid positives. Competing heads need to fit the entire minibatch.
    logp = F.log_softmax(6*matrix[:n],dim=1)
    by_path = -(logp*flags[:n]).sum()/len(positives)
    by_head = -(F.log_softmax(6*matrix,dim=0)*flags).sum()/len(positives)
    align = ((1-matrix)*flags).sum()/len(positives)
    return by_path + .25*by_head + .25*align


@torch.inference_mode()
def rank_path(model, path, candidates, *, scope="global", use_graph=True):
    """Read-only neural hypothesis. Never inserted as evidence."""
    from ..cognition.graph import name
    if not isinstance(path,list) or not path or not isinstance(candidates,list) or not candidates:
        raise ValueError("Provide a relation path and candidate heads")
    steps = tuple((name(r.lstrip("^")), -1 if r.startswith("^") else 1) for r in path)
    heads = list(dict.fromkeys(map(name,candidates)))
    from ..cognition.supervision import active_chains,relation_peers
    from ..cognition.graph import normalize
    peers = relation_peers(active_chains(model.db,normalize(scope)),
                           focus={r for r,_ in steps}) if use_graph else {}
    scores = _path_matrix(model,[steps],heads,peers=peers)
    if scores is None:
        return dict(stop="oov", ranked=[], verified=False)
    ranked = sorted(zip(heads, scores[0].tolist()), key=lambda x:-x[1])
    return dict(stop="neural_hypothesis", ranked=ranked, verified=False, pooled_roles={r:peers[r] for r,_ in steps if r in peers})


@torch.inference_mode()
def hybrid_answer(model, query, scope="global", *, budget=512):
    """Order only graph-supported alternatives. No neural promotion or writes."""
    from ..cognition.query import Engine
    from ..cognition.graph import name
    from ..cognition.supervision import signed_chain
    engine = Engine(model.db)
    z = engine.ask(query, scope, budget=budget, allow_observed=False)
    if z["stop"] != "supported" or z.get("hypothetical"):
        return z
    parsed = engine.parse(query,scope) if isinstance(query,str) else query
    if not parsed or "subject" not in parsed or parsed.get("check") is not None:
        return z
    path = parsed.get("path") or [parsed.get("relation")]
    if len(path) != 1 or not path[0] or parsed.get("direction","forward")!="forward":
        return z
    labels = z.get("labels") or []
    subject = parsed["subject"]
    sid = engine.g.locate(subject,scope)
    subject = engine.g.entity(sid)[1] if sid else subject
    r = name(path[0])
    hints = {}
    if len(labels)>1:
        vec = _vectors(model,[subject,r,*labels])
        if all(x in vec for x in [subject,r,*labels]):
            q = model.blocks[0].query(vec[subject]+vec[r])
            scores = F.cosine_similarity(q[None], torch.stack([vec[x] for x in labels]))
            hints["ranked_labels"] = sorted(zip(labels,scores.tolist()),key=lambda v:-v[1])
            z["labels"] = [x for x,_ in hints["ranked_labels"]]
            z["answer"] = "; ".join(z["labels"])
    for item in z.get("trace",()):
        if item.get("type")=="rule":
            chain = signed_chain(item["program"])
            if chain:
                steps,head=chain
                score=_path_matrix(model,[steps],[head])
                if score is not None:
                    hints.setdefault("rule_cosines",{})[item["id"]] = float(score[0,0])
    if hints:
        z["neural"] = hints
    return z
