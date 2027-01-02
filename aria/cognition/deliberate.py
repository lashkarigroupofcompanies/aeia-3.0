"""Evidence-based bounded deliberation with conflict checks; no external actions."""
from .query import Engine, result

def deliberate(db, query, *, scope="global", attempts=6, budget=512, depth=None):
    """Vary the search budget, verify with full resources, and abstain on conflicts.

    Multiple searches of the same evidence are NOT independent confirmation.
    """
    if type(attempts) is not int or not 1 <= attempts <= 12:
        raise ValueError("Attempts must be between 1 and 12")
    if depth is None:
        depth=budget
    if type(budget) is not int or budget < 1 or type(depth) is not int or depth < 0:
        raise ValueError("Invalid reasoning budget or depth")
    if isinstance(query, dict) and "depth" in query:
        requested = query["depth"]
        if type(requested) is not int or requested < 0 or requested > budget:
            raise ValueError("Invalid requested depth")
    engine = Engine(db)
    # Apply the requested proof depth to natural-language routes as well.
    if isinstance(query,str) and query.strip():
        from .reasoning_ext import math_route,sequence_route
        if math_route(query) is None and sequence_route(query) is None:
            parsed=engine.parse(query,scope)
            if parsed and not parsed.get("birth_year"):
                query=parsed
    stages = ("direct facts", "shallow proof", "expanded proof",
              "deeper proof", "conflict check", "full budget")
    log = []
    observed = []
    conflict = None
    for i in range(attempts):
        local_budget = max(1, budget * (i + 1) // attempts)
        if isinstance(query, dict):
            candidate = dict(query)
            desired = candidate.get("depth", depth)
            candidate["depth"] = min(desired, local_budget,
                                     desired if attempts==1 else (desired*i)//(attempts-1))
        else:
            candidate = query
        answer = engine.ask(candidate, scope, budget=local_budget,
                            allow_observed=False)
        log.append(dict(pass_number=i+1, stage=stages[min(i, len(stages)-1)],
                        budget=local_budget, stop=answer["stop"],
                        answer=answer.get("answer", ""),
                        confidence=answer.get("confidence", 0)))
        if answer["stop"] in ("ambiguous", "conflict"):
            conflict = answer
        if answer["stop"] == "supported" and answer.get("answer"):
            observed.append(answer["answer"])
    if conflict is not None:
        return dict(conflict, deliberation=log, verified=False)
    if len(set(observed)) > 1:
        return dict(result(stop="ambiguous", method="inconsistent search results"),
                    deliberation=log, verified=False)
    final_query = dict(query) if isinstance(query, dict) else query
    if isinstance(final_query, dict):
        final_query["depth"] = min(final_query.get("depth", depth), budget)
    verified = engine.ask(final_query, scope, budget=budget,
                          allow_observed=False)
    if verified["stop"] != "supported" or not verified.get("answer"):
        return dict(verified, deliberation=log, verified=False)
    if observed and verified["answer"] not in set(observed):
        return dict(result(stop="ambiguous", method="inconsistent final verification"),
                    deliberation=log, verified=False)
    return dict(verified, deliberation=log, verified=True)
