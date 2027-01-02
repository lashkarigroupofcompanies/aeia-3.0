"""Coordinate causal language updates, spaced rehearsal and semantic targets."""
from ..cognition.pipeline import (lexical_tokens, replay_budget, replay_sample,
                                  retain_replay, rehearsal_allowed)
from ..cognition.schema import metric


def train_joint(model, stream, start, records, targets, rate, window, context, prompt):
    db = model.db
    steps = model.optimizer_steps
    records = targets.allowed_records(records)
    fresh = [(r,"language") for r in records]
    fresh.extend((r,"lesson") for r in targets.lessons)
    prior = replay_sample(db,stream,start,replay_budget(db,stream,len(fresh),rate),with_keys=True) if fresh else []
    total, tokens, lexical, replayed = 0., 0, 0, 0
    # Check old labels against their own source's scope before rehearsal.
    # Rehearse between groups so later streams cannot dominate every update.
    events = []
    for i,event in enumerate(fresh):
        events.append(event)
        a,b = i*len(prior)//len(fresh), (i+1)*len(prior)//len(fresh)
        events.extend((old,"replay") for old in prior[a:b])
    retained,old_questions = [],[]
    corrections=[]
    for record,kind in events:
        replay = kind=="replay"
        if replay:
            scope,record,key = record
            if not rehearsal_allowed(db,record,scope,key):
                metric(db,stream,"stale_replay_skipped")
                continue
            replayed += 1
            if isinstance(record,tuple) and scope==targets.scope:old_questions.append(record)
        words=lexical_tokens(record)
        if not replay:
            lexical+=len(words)
        correction=kind=="lesson" and record in targets.corrections
        baseline=response_score(model,record) if correction else None
        if kind=="language" or correction:
            retained.append(record)
        loss,n=model.train_document(words,window,answer_only=not isinstance(record,str),
                                    observe=not replay,context_windows=context,
                                    prompt_windows=prompt,defer_loss=True)
        total+=loss
        tokens+=n
        if correction:
            corrections.append((record,baseline))
    current=[r for r in retained if isinstance(r,tuple)]
    if current and (old_questions or len(current)>1):
        updates=rehearse_answers(model,old_questions,current)
        if updates:
            metric(db,stream,"answer_rehearsal_updates",updates)
    ranked = targets.optimize(model)
    # Compare annotated emotions only against other emotion labels. Keep
    # unrelated instruction answers out of the classification objective.
    if len(targets.annotations)>1:
        updates=rehearse_answers(model,[],targets.annotations)
        if updates:
            metric(db,stream,"emotion_contrast_updates",updates)
    # Re-evaluate only after all ordinary gradient steps in this batch.
    for record,baseline in corrections:
        improved=calibrate_response(model,record,baseline)
        metric(db,stream,"corrections_improved",int(improved))
    mean=float(total/tokens) if tokens else None
    if events or ranked:
        model.save()
    if retained:
        retain_replay(db,retained,stream,references=targets.references)
    return lexical, tokens, model.optimizer_steps-steps, ranked, replayed, mean


def response_score(model,record):
    """Teacher-forced score, worst target margin and corresponding feature.

    Include the end boundary. A strong first token alone is insufficient to
    distinguish two multi-token answers sharing a prefix.
    """
    import torch
    from ..learning import END, REPLY
    from .window import Window
    with torch.no_grad():
        state,hidden,replying=None,None,False
        values,margins,ids,features=[],[],[],[]
        batch=Window()
        batch.defer_tail=False
        for token in lexical_tokens(record):
            idx=model.memory.frequency.lookup(token)
            if idx is None:
                return None
            if replying:
                logits=model.words.weight[:model.last_id+1] @ hidden
                values.append(logits.log_softmax(-1)[idx])
                score=logits[idx].clone()
                logits[idx]=-torch.inf
                margins.append(score-logits.max())
                ids.append(idx)
                features.append(hidden.detach())
            if token==END:
                break
            hidden,state,_,_=model.step(idx,state,token,_batch=batch)
            replying=replying or token==REPLY
        worst,position=torch.stack(margins).min(0)
        i=int(position)
        others=[h for t,h in zip(ids,features) if t!=ids[i]]
        return float(torch.stack(values).mean()),float(worst),ids[i],features[i],others


def adjustment_directions(feature,others):
    """Try the direct update first. If another answer position competes for
    this word, reduce spillover by projecting away its shared components."""
    import torch
    yield feature
    if others:
        # Move away from the most confusable different target. The
        # normalized difference increases the target score while decreasing
        # the score of that word at the competing position.
        unit=torch.nn.functional.normalize(feature,dim=0)
        other=torch.nn.functional.normalize(torch.stack(others),dim=1)
        yield unit-other[(other @ unit).argmax()]


def calibrate_response(model,record,baseline):
    """Correct the weakest part of a validated response, rescoring every step.

    Changes to tied embeddings may also affect the prompt and later tokens.
    Only retain steps that improve both mean likelihood and worst margin.
    """
    import torch
    with torch.no_grad():
        current=response_score(model,record)
        start=baseline or current
        for _ in range(12):
            likelihood,margin,idx,hidden,others=current
            if margin>=.15 and likelihood>=start[0]:
                break
            row=model.words.weight[idx]
            original=row.clone()
            accepted=False
            try:
                for direction in adjustment_directions(hidden,others):
                    norm=float(direction.norm())
                    if not norm>1.e-7:
                        continue
                    slope=max(1.e-7,float(direction @ hidden)/norm)
                    size=min(max(.05,.2-margin)/slope,.25*float(original.norm()))
                    for scale in (1.,.5,.25):
                        row.copy_(original+direction*(size*scale/norm))
                        candidate=response_score(model,record)
                        if candidate[0]>likelihood and candidate[1]>margin:
                            current=candidate
                            accepted=True
                            break
                    if accepted:
                        break
            finally:
                if not accepted:
                    row.copy_(original)
            if not accepted:
                break
        return current[0]>start[0] and current[1]>start[1]


def rehearse_answers(model,prior,current):
    """Contrast labels at each shared prefix where valid responses diverge.

    A prompt with more than one answer is excluded from this auxiliary loss.
    The ordinary teacher-forced objective still sees all legitimate answers.
    """
    from collections import defaultdict
    from ..learning import tokenize,ASK,REPLY,END
    from .window import Window
    import torch
    import torch.nn.functional as F
    lookup=model.memory.frequency.lookup
    choices=defaultdict(set)
    for q,a in [*prior,*current]:
        choices[q].add(a)
    selected={}
    for group,limit in ((prior,4),(current,8)):
        for q,a in group:
            if len(selected)>=limit:break
            if q in selected or len(choices[q])>1:continue
            prompt=tokenize(q)
            answer=tokenize(a)
            if len(prompt)>64 or not answer:continue
            selected[q]=(prompt,(answer+[END])[:16])
    if len(selected)<2:return 0
    branches=defaultdict(dict)
    for q,(_,answer) in selected.items():
        for i,word in enumerate(answer):
            branches[tuple(answer[:i])][q]=lookup(word)
    groups={prefix:labels for prefix,labels in branches.items()
            if None not in labels.values() and len(set(labels.values()))>1}
    if not groups:return 0
    last=defaultdict(int)
    for prefix,labels in groups.items():
        for q in labels:
            last[q]=max(last[q],len(prefix))
    # Additional contrast only when old and new prompts compete. Limit
    # auxiliary work on long prompts. The normal language loss sees all tokens.
    old={q for q,_ in prior} - {q for q,_ in current}
    mixed=any(old.intersection(group) and set(group)-old for group in groups.values())
    cost=sum(2+len(selected[q][0])+depth for q,depth in last.items())
    passes=min(3,max(1,128//cost)) if mixed else 1
    for _ in range(passes):
        batch=Window()
        batch.defer_tail=False
        model.optimizer.zero_grad(set_to_none=True)
        features={}
        for q,depth in last.items():
            prompt,answer=selected[q]
            state=None
            for word in [ASK,*prompt]:
                _,state,_,_=model.step(lookup(word) or 0,state,word,_batch=batch)
            for i,word in enumerate([REPLY,*answer[:depth]]):
                x,state,_,_=model.step(lookup(word) or 0,state,word,_batch=batch)
                features[q,i]=x
        losses=[]
        for prefix,labels in groups.items():
            classes=list(dict.fromkeys(labels.values()))
            x=torch.stack([features[q,len(prefix)] for q in labels])
            scores=x @ model.words.weight[classes].T
            y=torch.tensor([classes.index(i) for i in labels.values()],device=x.device)
            losses.append(F.cross_entropy(scores,y))
        torch.stack(losses).mean().backward()
        batch.merge(model.words.weight)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        model.optimizer.step()
        model.optimizer_steps+=1
    return passes
