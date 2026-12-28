"""Bounded exact arithmetic, sequence induction, multilingual cues and evidence logic.

No corpus answer keys, arbitrary execution or external calls. Finite pattern
hypotheses are explicitly distinguished from deductive proofs and learned rules.
"""
from fractions import Fraction
from decimal import Decimal
from collections import defaultdict, deque
import re
import unicodedata
import json

from .graph import normalize, name
from .schema import require_tx, bump, metric, js
from .rules import triple

_MAX_EXPRESSION = 256
_MAX_BITS = 512
_MAX_SEQUENCE = 32
_INT_LIMIT = 48

class BoundsError(ValueError):
    """Input or arithmetic exceeds a declared bound."""


def _bounded(value):
    if value.numerator.bit_length() > _MAX_BITS or value.denominator.bit_length() > _MAX_BITS:
        raise BoundsError("Numeric bound exceeded")
    return value


def _unicode_digits(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(str(unicodedata.decimal(ch)) if ch.isdecimal() else ch for ch in text)


def as_fraction(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal, Fraction)):
        raise ValueError("Expected a finite rational number")
    text = _unicode_digits(str(value)).strip()
    if len(text) > 100 or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:/[0-9]+)?", text):
        raise ValueError("Use a finite decimal, integer or simple fraction")
    if "/" in text:
        x, y = text.split("/")
        if "." in x:
            raise ValueError("Fraction numerator must be integer")
        if len(x.lstrip("+-")) > _INT_LIMIT or len(y) > _INT_LIMIT:
            raise BoundsError("Input digit limit exceeded")
    elif len(text.replace(".", "").lstrip("+-")) > _INT_LIMIT:
        raise BoundsError("Input digit limit exceeded")
    return _bounded(Fraction(text))


def format_fraction(value):
    value = _bounded(value)
    n, d = value.numerator, value.denominator
    if d == 1:
        return str(n)
    # Exact terminating decimals when compact; no unmarked float approximation.
    denom, twos, fives = d, 0, 0
    while denom % 2 == 0:
        denom //= 2
        twos += 1
    while denom % 5 == 0:
        denom //= 5
        fives += 1
    digits = max(twos, fives)
    if denom != 1 or digits > 30:
        return f"{n}/{d}"
    s = str(abs(n) * 2 ** (digits - twos) * 5 ** (digits - fives)).zfill(digits + 1)
    return ("-" if n < 0 else "") + s[:-digits] + "." + s[-digits:]


_TOKEN = re.compile(r"\s*(?:(?P<number>[0-9]+(?:\.[0-9]*)?|\.[0-9]+)|(?P<operator>\*\*|//|<=|>=|==|!=|[+\-*/%^()<>]))")
_WORD_OPERATORS = (
    (r"\braised to(?: the power of)?\b", "^"),
    (r"\bmultiplied by\b", "*"), (r"\bdivided by\b", "/"),
    (r"\bgreater than or equal to\b", ">="), (r"\bless than or equal to\b", "<="),
    (r"\bgreater than\b", ">"), (r"\bless than\b", "<"),
    (r"\b(?:is )?not equal to\b", "!="), (r"\b(?:is )?equal to\b", "=="),
    (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\btimes\b", "*"),
    (r"\bmodulo\b", "%"), (r"\bmod\b", "%"),
)


class _Parser:
    def __init__(self, text):
        self.tokens, self.pos, self.calls = [], 0, 0
        offset = 0
        while offset < len(text):
            found = _TOKEN.match(text, offset)
            if not found:
                raise ValueError("Unsupported arithmetic token")
            self.tokens.append(found.group(found.lastgroup))
            offset = found.end()
            if len(self.tokens) > 64:
                raise BoundsError("Too many tokens")
        if not self.tokens:
            raise ValueError("Empty expression")

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def pop(self):
        token = self.peek()
        if token is None:
            raise ValueError("Incomplete arithmetic")
        self.pos += 1
        return token

    def expr(self, minimum=0):
        self.calls += 1
        if self.calls > 64:
            raise BoundsError("Expression nesting exceeded")
        token = self.pop()
        if token in ("+", "-"):
            lhs = self.expr(30)  # Exponentiation binds tighter than unary signs.
            if token == "-":
                lhs = -lhs
        elif token == "(":
            lhs = self.expr()
            if self.pop() != ")":
                raise ValueError("Missing closing parenthesis")
        else:
            lhs = as_fraction(token)
        priorities = {"+": 10, "-": 10, "*": 20, "/": 20, "//": 20, "%": 20, "^": 40, "**": 40}
        while self.peek() in priorities and priorities[self.peek()] >= minimum:
            op = self.pop()
            priority = priorities[op]
            rhs = self.expr(priority if op in ("^", "**") else priority + 1)
            if op == "+":
                lhs += rhs
            elif op == "-":
                lhs -= rhs
            elif op == "*":
                lhs *= rhs
            elif op == "/":
                lhs /= rhs
            elif op == "//":
                lhs = Fraction(lhs // rhs)
            elif op == "%":
                if lhs.denominator != 1 or rhs.denominator != 1:
                    raise ValueError("Modulo requires integer operands")
                lhs %= rhs
            else:
                if rhs.denominator != 1 or abs(rhs) > 32:
                    raise BoundsError("Power requires integer exponent from -32 to 32")
                # Avoid large intermediates before computing the exponent.
                if max(lhs.numerator.bit_length(), lhs.denominator.bit_length()) * abs(rhs) > _MAX_BITS + 32:
                    raise BoundsError("Power would exceed numeric bound")
                if lhs == 0 and rhs == 0:
                    raise ValueError("Zero to zero is outside this policy")
                lhs **= int(rhs)
            lhs = _bounded(lhs)
        return lhs

    def parse(self):
        lhs = self.expr()
        op = self.peek()
        if op in ("==", "!=", "<", ">", "<=", ">="):
            self.pop()
            rhs = self.expr()
            if self.peek() is not None:
                raise ValueError("Only one comparison is supported")
            return {"==": lhs == rhs, "!=": lhs != rhs, "<": lhs < rhs,
                    ">": lhs > rhs, "<=": lhs <= rhs, ">=": lhs >= rhs}[op]
        if op is not None:
            raise ValueError("Trailing expression tokens")
        return lhs


def exact_math(text):
    """Exact bounded expression result, not language-model or trained knowledge."""
    if not isinstance(text, str) or len(text) > _MAX_EXPRESSION:
        raise BoundsError("Expression length exceeded")
    s = _unicode_digits(text).casefold().translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "≤": "<=", "≥": ">=", "≠": "!="}))
    for pattern, replacement in _WORD_OPERATORS:
        s = re.sub(pattern, replacement, s)
    z = _Parser(s.strip()).parse()
    return ("true" if z else "false") if type(z) is bool else format_fraction(z)


def math_route(text):
    """Only route explicit arithmetic or a whole numeric expression."""
    q = _unicode_digits(text).casefold().strip().rstrip("?!。")
    prefix = re.match(r"^(?:calculate|compute|evaluate|what is|what's|solve|is)\s+", q)
    body = q[prefix.end():] if prefix else q.lstrip("¿").strip()
    for pattern, replacement in _WORD_OPERATORS:
        body = re.sub(pattern, replacement, body)
    body = body.translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "≤": "<=", "≥": ">=", "≠": "!="}))
    if not body or not re.fullmatch(r"[0-9.\s+\-*/%^<>=!()]+", body):
        return None
    if not re.search(r"\d", body) or not re.search(r"[+\-*/%^<>=!]", body):
        return None
    try:
        return {"answer": exact_math(body), "stop": "supported", "method": "built-in exact arithmetic", "confidence": 1, "trace": [{"expression": body, "numeric_type": "exact rational"}]}
    except (ValueError, ArithmeticError):
        return {"answer": "", "stop": "unknown", "method": "unsupported or bounded exact arithmetic", "confidence": 0, "trace": []}


def _seq(prefix):
    if not isinstance(prefix, (list, tuple)) or not 3 <= len(prefix) <= _MAX_SEQUENCE:
        raise ValueError("Use a prefix of 3–32 numbers")
    return tuple(as_fraction(x) for x in prefix)


def _all_equal(items):
    return bool(items) and all(x == items[0] for x in items)


def _difference(xs):
    return tuple(_bounded(b - a) for a, b in zip(xs, xs[1:]))


def _diff_next(xs, degree):
    if len(xs) < degree + 2:
        return None
    levels = [xs]
    for _ in range(degree):
        levels.append(_difference(levels[-1]))
    if not _all_equal(levels[-1]) or (degree > 0 and levels[-1][0] == 0):
        return None
    ans = levels[-1][-1]
    for vals in reversed(levels[:-1]):
        ans = _bounded(vals[-1] + ans)
    return ans


def _geometric(xs):
    if len(xs) < 4 or xs[0] == 0 or xs[1] == xs[0]:
        return None
    r = _bounded(xs[1] / xs[0])
    if all(b == a * r for a, b in zip(xs, xs[1:])):
        return _bounded(xs[-1] * r)
    return None


def _recurrence(xs, sign):
    if len(xs) < 5 or _all_equal(xs):
        return None
    if all(xs[i] == xs[i-1] + sign * xs[i-2] for i in range(2, len(xs))):
        return _bounded(xs[-1] + sign * xs[-2])
    return None


def _periodic(xs, period):
    if len(xs) < 2 * period or _all_equal(xs):
        return None
    if all(xs[i] == xs[i-period] for i in range(period, len(xs))):
        return xs[len(xs) - period]
    return None


def _periodic_delta(xs, period):
    ds = _difference(xs)
    value = _periodic(ds, period)
    return _bounded(xs[-1] + value) if value is not None else None


MODELS = {
    "constant": lambda x: _diff_next(x, 0),
    "arithmetic": lambda x: _diff_next(x, 1),
    "quadratic": lambda x: _diff_next(x, 2),
    "cubic": lambda x: _diff_next(x, 3),
    "geometric": _geometric,
    "sum_recurrence": lambda x: _recurrence(x, 1),
    "difference_recurrence": lambda x: _recurrence(x, -1),
    **{f"periodic_{p}": lambda x, p=p: _periodic(x, p) for p in (2, 3, 4)},
    **{f"periodic_delta_{p}": lambda x, p=p: _periodic_delta(x, p) for p in (2, 3, 4)},
}


def _predict(seq, models):
    out = {}
    for key in models:
        try:
            value = MODELS[key](seq)
            if value is not None:
                out[key] = format_fraction(value)
        except (ValueError, ArithmeticError):
            pass
    return out


_SEQUENCE_DDL = (
    """CREATE TABLE IF NOT EXISTS r6_sequence_examples(
    id INTEGER PRIMARY KEY, scope TEXT NOT NULL, family TEXT NOT NULL,
    prefix TEXT NOT NULL, next_value TEXT NOT NULL, positive INTEGER NOT NULL CHECK(positive IN(0,1)),
    stream TEXT NOT NULL, byte INTEGER NOT NULL, ordinal INTEGER NOT NULL,
    UNIQUE(stream,byte,ordinal))""",
    """CREATE INDEX IF NOT EXISTS r6_sequence_family ON r6_sequence_examples(scope,family,id)""",
    """CREATE TABLE IF NOT EXISTS r6_sequence_models(
    scope TEXT NOT NULL, family TEXT NOT NULL, model TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN('candidate','accepted','rejected')),
    support INTEGER NOT NULL, negative_hits INTEGER NOT NULL,
    PRIMARY KEY(scope,family,model)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS r6_sequence_distinct(
    scope TEXT NOT NULL, family TEXT NOT NULL, prefix TEXT NOT NULL,
    next_value TEXT NOT NULL, positive INTEGER NOT NULL,
    PRIMARY KEY(scope,family,prefix,next_value,positive)) WITHOUT ROWID""",
    """CREATE TABLE IF NOT EXISTS r6_sequence_stats(
    scope TEXT NOT NULL, family TEXT NOT NULL, positive_count INTEGER NOT NULL,
    positive_prefixes INTEGER NOT NULL, negative_count INTEGER NOT NULL,
    PRIMARY KEY(scope,family)) WITHOUT ROWID""",
)


def _sequence_stats_enabled(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='r6_sequence_stats'").fetchone())


def initialize_sequences(db):
    require_tx(db)
    existed = _sequence_stats_enabled(db)
    for sql in _SEQUENCE_DDL:
        db.execute(sql)
    if not existed:
        # Additive recovery for an earlier experimental schema. Fresh training
        # has no previous rows. Rebuild counters once, not per new row.
        old = db.execute("SELECT DISTINCT scope,family,prefix,next_value,positive FROM r6_sequence_examples ORDER BY scope,family,prefix,next_value,positive")
        db.execute("DELETE FROM r6_sequence_models")
        for row in old:
            _update_sequence_stats(db, *row)


def _sequence_enabled(db):
    return bool(db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='r6_sequence_models'").fetchone())


def _update_sequence_stats(db, scope, family, prefix, next_value, positive):
    """Online sufficient statistics: O(number of model families) per unique row.

    Preserve all raw provenance separately; repeated evidence has no statistical
    effect, and old examples need not be reread for each new training record.
    """
    prior_prefix = db.execute("""SELECT 1 FROM r6_sequence_distinct
        WHERE scope=? AND family=? AND prefix=? AND positive=1 LIMIT 1""", (scope, family, prefix)).fetchone()
    accepted = db.execute("INSERT OR IGNORE INTO r6_sequence_distinct VALUES(?,?,?,?,?)",
                          (scope, family, prefix, next_value, positive)).rowcount
    if not accepted:
        return False
    db.execute("""INSERT INTO r6_sequence_stats VALUES(?,?,?,?,?)
        ON CONFLICT(scope,family) DO UPDATE SET
        positive_count=positive_count+excluded.positive_count,
        positive_prefixes=positive_prefixes+excluded.positive_prefixes,
        negative_count=negative_count+excluded.negative_count""",
        (scope, family, positive, int(bool(positive) and prior_prefix is None), 1-positive))
    predictions = _predict(_seq(json.loads(prefix)), MODELS)
    for key in MODELS:
        hit = predictions.get(key) == next_value
        db.execute("""INSERT INTO r6_sequence_models VALUES(?,?,?,'rejected',?,?)
            ON CONFLICT(scope,family,model) DO UPDATE SET
            support=support+excluded.support,negative_hits=negative_hits+excluded.negative_hits""",
            (scope, family, key, int(bool(positive) and hit), int(not positive and hit)))
    positives, distinct_prefixes = db.execute("""SELECT positive_count,positive_prefixes
        FROM r6_sequence_stats WHERE scope=? AND family=?""", (scope, family)).fetchone()
    scores = db.execute("SELECT model,support,negative_hits FROM r6_sequence_models WHERE scope=? AND family=?",
                        (scope, family)).fetchall()
    eligible = [k for k, sup, bad in scores if positives and sup == positives and not bad]
    best = eligible[0] if len(eligible) == 1 and distinct_prefixes >= 2 else None
    for k, _, _ in scores:
        status = "accepted" if k == best else ("candidate" if k in eligible else "rejected")
        db.execute("UPDATE r6_sequence_models SET status=? WHERE scope=? AND family=? AND model=?",
                   (status, scope, family, k))
    return True


def record_sequence_example(db, record, *, stream, byte, ordinal=0, scope="global"):
    """Supervised model selection; online exact deduplication and revocation."""
    require_tx(db)
    if not isinstance(record, dict) or not {"family", "prefix", "next"} <= set(record) or set(record) - {"family", "prefix", "next", "positive"}:
        raise ValueError("sequence_example requires family,prefix,next and optional positive")
    if type(byte) is not int or byte < 0 or type(ordinal) is not int or ordinal < 0:
        raise ValueError("Invalid record position")
    scope, family = normalize(scope), name(record["family"])
    prefix = js([format_fraction(x) for x in _seq(record["prefix"])])
    nxt, pos = format_fraction(as_fraction(record["next"])), record.get("positive", True)
    if type(pos) is not bool:
        raise ValueError("Invalid sequence example polarity")
    if not _sequence_stats_enabled(db):
        initialize_sequences(db)
    row = (scope, family, prefix, nxt, int(pos), str(stream), byte, ordinal)
    old = db.execute("SELECT scope,family,prefix,next_value,positive,stream,byte,ordinal FROM r6_sequence_examples WHERE stream=? AND byte=? AND ordinal=?", (stream, byte, ordinal)).fetchone()
    if old:
        if old != row:
            raise ValueError("Sequence example identity collision")
        return False
    db.execute("INSERT INTO r6_sequence_examples(scope,family,prefix,next_value,positive,stream,byte,ordinal) VALUES(?,?,?,?,?,?,?,?)", row)
    if _update_sequence_stats(db, scope, family, prefix, nxt, int(pos)):
        bump(db)
        metric(db, stream, "sequence_distinct_examples")
    metric(db, stream, "sequence_examples")
    return True


def sequence_answer(prefix, *, db=None, family=None, scope="global"):
    xs = _seq(prefix)
    if family is None:
        models = MODELS
        method = "built-in finite sequence hypotheses"
        confidence = .65  # Finite prefixes generally admit infinitely many continuations.
    else:
        method = "learned sequence family"
        if db is None or not _sequence_enabled(db):
            models = ()
        else:
            models = [r[0] for r in db.execute("SELECT model FROM r6_sequence_models WHERE scope=? AND family=? AND status='accepted'", (normalize(scope), name(family))) if r[0] in MODELS]
        confidence = .8
    found = _predict(xs, models)
    trace = [{"model": k, "next": v} for k, v in sorted(found.items())]
    possible = sorted(set(found.values()))
    if not possible:
        return dict(answer="", stop="unknown", method=method, confidence=0, trace=trace)
    if len(possible) > 1:
        return dict(answer="", stop="ambiguous", method=method, confidence=0, trace=trace, candidates=possible)
    return dict(answer=possible[0], stop="supported", method=method, confidence=confidence, trace=trace, finite_hypothesis=True)


def sequence_route(text):
    q = _unicode_digits(text).casefold().strip()
    m = re.fullmatch(r"(?:find the next (?:number|term)(?: in(?: the)? (?:sequence|series))?|next (?:term|number)(?: in(?: the)? (?:sequence|series))?|what (?:comes|is) next(?: in(?: the)? (?:sequence|series))?|(?:complete|continue)(?: the)? (?:sequence|series)|(?:sequence|series))\s*[:：]?\s*(.*)", q)
    if not m:
        return None
    body = m[1].strip().rstrip("?。.! ")
    # Natural prompts must use separators, not arbitrary prose or embedded values.
    body = re.sub(r"[,;]\s*[_?…]+\s*$", "", body)
    body = body.rstrip(",; ")
    parts = re.split(r"\s*[,;]\s*", body)
    try:
        return sequence_answer(parts)
    except (ValueError, ArithmeticError):
        return dict(answer="", stop="unknown", method="unsupported sequence prefix", confidence=0, trace=[])


def _cjk(ch):
    cp = ord(ch)
    return (0x3400 <= cp <= 0x9FFF or 0x20000 <= cp <= 0x323AF
            or 0x3040 <= cp <= 0x30FF or 0xAC00 <= cp <= 0xD7AF
            or 0x0E00 <= cp <= 0x0E7F)


def token_spans(text, max_tokens=None):
    """Unicode-preserving word spans; CJK/Thai per-character segmentation.

    Combining marks attach to their base. Original normalized span text can be
    retrieved, so a subject inside a no-space language still matches graph IDs.
    No transliteration, language guessing or translation claims.
    """
    s = normalize(text)
    out = []
    i = 0
    while i < len(s):
        ch = s[i]
        cat = unicodedata.category(ch)
        if ch == "@":
            out.append((ch, i, i+1))
            i += 1
        elif cat[0] in ("L", "N") or cat[0] == "M":
            j = i + 1
            if _cjk(ch):
                while j < len(s) and unicodedata.category(s[j])[0] == "M":
                    j += 1
            else:
                while j < len(s):
                    c = s[j]
                    typ = unicodedata.category(c)[0]
                    if _cjk(c) or not (typ in ("L", "N", "M") or c in ("'", "-", "’", "_")):
                        break
                    j += 1
            out.append((s[i:j], i, j))
            i = j
        else:
            i += 1
        if max_tokens is not None and len(out) > max_tokens:
            return s, out
    return s, out


def _truth(result):
    if result.get("stop") in {"conflict", "ambiguous"}:
        return "conflict"
    if result.get("stop") != "supported":
        return "unknown"
    if result.get("answer", "").casefold() in {"yes", "true"}:
        return "true"
    if result.get("answer", "").casefold() in {"no", "false"}:
        return "false"
    return "unknown"


def evaluate_logic(expression, atom):
    """Strong Kleene logic with a separate contradiction state.

    'not' never means absent-from-database; it requires known false. An explicit
    conditional scenario supplies temporary overlay facts, not asserted truth.
    """
    seen = 0
    confidence = 1.0
    trace = []
    exhausted = False

    def invert(v):
        return {"true": "false", "false": "true"}.get(v, v)

    def combine(op, values):
        if "conflict" in values:
            return "conflict"
        if op == "and":
            return "false" if "false" in values else ("true" if all(v == "true" for v in values) else "unknown")
        if op == "or":
            return "true" if "true" in values else ("false" if all(v == "false" for v in values) else "unknown")
        if op == "implies":
            return combine("or", [invert(values[0]), values[1]])
        if op == "iff":
            return combine("and", [combine("implies", values), combine("implies", list(reversed(values)))])
        raise ValueError("Unsupported logic operator")

    def walk(node, depth):
        nonlocal seen, confidence, exhausted
        seen += 1
        if seen > 32 or depth > 8 or not isinstance(node, dict) or len(node) != 1:
            raise BoundsError("Logic query bound or invalid expression")
        op, value = next(iter(node.items()))
        if op == "atom":
            answer = atom(triple(value))
            v = _truth(answer)
            if v in {"true", "false"}:
                confidence = min(confidence, answer.get("confidence", 0))
            trace.append({"atom": triple(value), "state": v, "evidence": answer.get("trace", [])[:8]})
            exhausted |= answer.get("stop") == "budget"
            return v
        if op == "compare":
            ans = exact_math(value)
            if ans not in {"true", "false"}:
                raise ValueError("Comparison needs a boolean expression")
            trace.append({"comparison": value, "state": ans, "method": "built-in exact arithmetic"})
            return ans
        if op == "not":
            return invert(walk(value, depth + 1))
        if op in {"and", "or", "implies", "iff"}:
            if not isinstance(value, list) or not 2 <= len(value) <= 8 or (op in {"implies", "iff"} and len(value) != 2):
                raise ValueError("Invalid logic operands")
            return combine(op, [walk(x, depth + 1) for x in value])
        raise ValueError("Unsupported logic operator")

    state = walk(expression, 0)
    answer = {"true": "yes", "false": "no"}.get(state, "")
    stop = "supported" if answer else ("conflict" if state == "conflict" else ("budget" if exhausted else "unknown"))
    return dict(answer=answer, stop=stop, method="bounded open-world logic", confidence=confidence if answer else 0, trace=trace, state=state)


def checked_overlay(graph, premises, scope):
    """Reject contradictory hypotheses; no mutation or hidden default truths."""
    if not isinstance(premises, (list, tuple)) or len(premises) > 64:
        raise ValueError("Hypothesis budget exceeded")
    proposed = defaultdict(set)
    for item in premises:
        s, r, o = triple(item)
        explicit = graph.check(s, r, o, scope)
        if explicit and (explicit["stop"] == "conflict" or explicit.get("answer") == "no"):
            return None, explicit.get("trace", [])
        direct = graph.resolve(s, r, scope)
        if direct["stop"] in {"ambiguous", "conflict"}:
            return None, direct.get("trace", [])
        proposed[(s, r)].add(o)
        pid = graph.pred_id(r)
        if pid is not None:
            cardinality = graph.db.execute("SELECT cardinality FROM r6_predicates WHERE id=?", (pid,)).fetchone()[0]
            if cardinality == "one":
                if len(proposed[(s, r)]) > 1:
                    return None, [{"hypotheses": sorted(proposed[(s, r)])}]
                if direct["stop"] == "supported" and all(normalize(x) != o for x in direct["labels"]):
                    return None, direct.get("trace", [])
    return [triple(item) for item in premises], []


def commonsense_answer(graph, subject, relation, value, scope="global", budget=64):
    """Evidence-backed defeasible defaults, not unrestricted commonsense.

    Schema convention: verified is_a/subclass_of links and verified
    typically_<predicate> facts on classes. Direct evidence is evaluated by the
    caller first. Nearest class with an applicable default wins; equal-depth
    contradictions and conflicting taxonomy abstain.
    """
    subject, relation, value = triple([subject, relation, value])
    confidence_cap = .65
    queue = deque([(subject, 0, [])])
    visited = set()
    current_depth = None
    options = defaultdict(list)
    max_steps = min(128, max(1, budget))
    steps = 0
    completed = True
    while queue:
        item, level, ancestry = queue.popleft()
        if current_depth is not None and level > current_depth:
            break
        cid = graph.locate(item, scope)
        identity = cid if cid is not None else ("label", item)
        if identity in visited:
            continue
        visited.add(identity)
        if steps >= max_steps:
            completed = False
            break
        steps += 1
        if level > 0:
            default = "typically_" + relation
            negative = graph.check(item, default, value, scope)
            direct = graph.resolve(item, default, scope)
            evidence = {"class": item, "distance": level, "taxonomy": ancestry, "evidence": direct.get("trace", [])[:8]}
            if negative:
                evidence["evidence"] = negative.get("trace", [])[:8]
                if negative["stop"] == "conflict":
                    return dict(answer="", stop="conflict", method="defeasible defaults", confidence=0, trace=[evidence])
                if negative.get("answer") == "no":
                    options["no"].append((min([negative.get("confidence", 0)] + [x["confidence"] for x in ancestry]), evidence))
                    current_depth = level
            if direct["stop"] in {"conflict", "ambiguous"}:
                return dict(answer="", stop=direct["stop"], method="defeasible defaults", confidence=0, trace=[evidence])
            if direct["stop"] == "supported" and any(normalize(label) == value for label in direct["labels"]):
                if negative and negative.get("answer") == "no":
                    return dict(answer="", stop="conflict", method="defeasible defaults", confidence=0, trace=[evidence])
                options["yes"].append((min([direct.get("confidence", 0)] + [x["confidence"] for x in ancestry]), evidence))
                current_depth = level
        if level >= 8 or current_depth is not None:
            continue
        taxonomy = graph.resolve(item, "is_a" if level == 0 else "subclass_of", scope)
        if taxonomy["stop"] in {"conflict", "ambiguous"}:
            return dict(answer="", stop=taxonomy["stop"], method="defeasible defaults", confidence=0, trace=taxonomy.get("trace", []))
        if taxonomy["stop"] == "supported":
            for label in sorted(set(taxonomy["labels"])):
                queue.append((normalize(label), level + 1, ancestry + [{"from": item, "to": label, "confidence": taxonomy.get("confidence", 0), "evidence": taxonomy.get("trace", [])[:8]}]))
    method = "defeasible defaults"
    if not completed:
        return dict(answer="", stop="budget", method=method, confidence=0, trace=[])
    if len(options) > 1:
        return dict(answer="", stop="conflict", method=method, confidence=0, trace=[ev for opts in options.values() for _, ev in opts[:8]])
    if not options:
        return dict(answer="", stop="unknown", method=method, confidence=0, trace=[])
    answer, opts = next(iter(options.items()))
    return dict(answer=answer, stop="supported", method=method, confidence=min(confidence_cap, max(c for c, _ in opts)), trace=[ev for _, ev in opts[:8]], defeasible=True)
