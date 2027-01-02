"""Normalize supervised formats without granting them factual authority."""
import json
import re

_PAIR = re.compile(r"^(?:user|human|prompter|question|q)\s*:\s*(.+?)\s+(?:assistant|answer|a)\s*:\s*(.+)$", re.I | re.S)
_TAG = re.compile(r"^<user>\s*(.+?)\s*<assistant>\s*(.+?)(?:<end>)?$", re.I | re.S)


def pair(q, a):
    if not all(isinstance(x, str) and x.strip() for x in (q,a)):
        raise ValueError("Instruction requires nonempty prompt and response strings")
    return q.strip(), a.strip()


def instruction(record):
    if "messages" in record:
        turns = record["messages"]
        if not isinstance(turns, list) or len(turns)<2:
            raise ValueError("Chat needs a user and an assistant")
        offset = int(isinstance(turns[0], dict) and turns[0].get("role") == "system")
        if (len(turns)-offset)%2:
            raise ValueError("Chat must start with a user after any system message")
        parts = []
        for i, msg in enumerate(turns):
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str) or not msg["content"].strip():
                raise ValueError("Invalid chat content")
            role = msg.get("role")
            if role == "system" and i == 0:
                parts.append("system: " + msg["content"])
                continue
            expected = "assistant" if (len(turns)-i)%2 else "user"
            if role != expected:
                raise ValueError("Chat must alternate roles and end with an assistant response")
            if i < len(turns)-1:
                parts.append((role + ": " if i < len(turns)-2 else "") + msg["content"])
        if turns[-2].get("role") != "user":
            raise ValueError("Missing final user turn")
        return pair("\n".join(parts),turns[-1]["content"])
    if "instruction" in record:
        q = record["instruction"]
        context = record.get("input","")
        if not isinstance(q,str) or not isinstance(context,str):
            raise ValueError("Invalid instruction or input")
        return pair(q + ("\n"+context if context else ""),record.get("output",record.get("response")))
    if "prompt" in record:
        return pair(record["prompt"],record.get("completion",record.get("response")))
    return pair(record.get("question"),record.get("answer"))


def from_text(text):
    """Conservative auto-detection for existing one-record-per-line streams."""
    if text.startswith("{") and text.endswith("}"):
        try:
            record = json.loads(text)
            if isinstance(record,dict):
                return instruction(record)
        except (ValueError,TypeError):
            return None
    if text[:10].lower().startswith(("user","human","prompter","question","q:","<user>")):
        match = _TAG.fullmatch(text) or _PAIR.fullmatch(text)
        if match:
            return pair(*match.groups())
    return None


_ROLE = re.compile(r"^(user|human|prompter|question|assistant|answer)\s*:\s*(.+)$", re.I | re.S)


class TurnReader:
    """Pair only adjacent explicitly labelled lines, including across a resume."""
    def __init__(self, db, stream, pos):
        self.db, self.stream = db, stream
        row=db.execute("SELECT prompt FROM r6_turn WHERE stream=? AND next_byte=?",(stream,pos)).fetchone()
        self.prompt=row[0] if row else None
        self.pairs=0

    def consume(self, text):
        prev,self.prompt=self.prompt,None
        parsed=from_text(text)
        if parsed:
            self.pairs+=1
            return parsed
        match=_ROLE.match(text)
        if match:
            role,content=match.groups()
            if role.lower() in ("user","human","prompter","question"):
                self.prompt=content
            elif prev:
                self.pairs+=1
                return pair(prev,content)
        return text

    def commit(self, end, eof):
        self.db.execute("DELETE FROM r6_turn WHERE stream=?",(self.stream,))
        if self.prompt and not eof:
            self.db.execute("INSERT INTO r6_turn VALUES(?,?,?)",(self.stream,end,self.prompt))
        if self.pairs:
            from .schema import metric
            metric(self.db,self.stream,"text_instruction_pairs",self.pairs)
