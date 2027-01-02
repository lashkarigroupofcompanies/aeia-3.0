"""Causal recurrent graph decoder with transactionally saved training state."""

import numpy as np
import heapq
import io
import math
import unicodedata
from functools import cached_property

import torch
from torch import nn
from torch.nn import functional as F
from .spelling import Spelling
from .window import Window
from ..reasoning import enabled
from ..reasoning.adapter import Adapter

END, ASK, REPLY = "<end>", "<user>", "<assistant>"


def compact_script(char):
    name = unicodedata.name(char, "")
    return name.startswith(
        ("CJK UNIFIED", "CJK COMPATIBILITY IDEOGRAPH", "HIRAGANA", "KATAKANA")
    )


def tokenize(text):
    tokens, word = [], []
    for i, char in enumerate(text):
        mark = unicodedata.category(char).startswith("M")
        apostrophe = (
            char in ("'", "\u2019") and i + 1 < len(text) and text[i + 1].isalnum()
        )
        if compact_script(char):
            if word:
                tokens.append("".join(word))
                word.clear()
            tokens.append(char)
        elif char.isalnum() or char == "_" or (word and (mark or apostrophe)):
            word.append(char)
        else:
            if word:
                tokens.append("".join(word))
                word.clear()
            if not char.isspace():
                tokens.append(char)
    if word:
        tokens.append("".join(word))
    return tokens


class Block(nn.Module):
    def __init__(self, width, modern=False):
        super().__init__()
        self.modern = modern
        self.sequence = nn.GRUCell(width, width)
        self.query = nn.Linear(width, width, bias=False)
        self.mix = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh())
        self.gain = nn.Parameter(torch.ones(()))
        if modern:
            self.context_gate = nn.Linear(2 * width, width)
            self.norm = nn.LayerNorm(width)
            self.feed_forward = nn.Sequential(nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width))
            self.ff_gain = nn.Parameter(torch.full((), .1))

    def combine(self, word, hidden, read):
        pair = torch.cat((hidden, read), dim=-1)
        change = self.mix(pair)
        if not self.modern:
            return word + self.gain * change
        fused = word + self.gain * torch.sigmoid(self.context_gate(pair)) * change
        return fused + self.gain * self.ff_gain * self.feed_forward(self.norm(fused))

    @cached_property
    def _sequence_view(self):
        # The public GRU sequence kernel uses the very same GRUCell parameters.
        # A non-registered view keeps optimizer and checkpoint keys unchanged.
        # Meta initialization consumes no training RNG or device memory.
        cell = self.sequence
        view = nn.GRU(cell.input_size, cell.hidden_size, device="meta")
        for name, parameter in cell.named_parameters():
            setattr(view, name + "_l0", parameter)
        return view

    def forward_window(self, words, initial, evidence, padding):
        # Each attention row can see only the evidence captured at that step.
        hidden, last = self._sequence_view(words, initial)
        scores = torch.bmm(evidence, self.query(hidden).unsqueeze(-1)).squeeze(-1)
        scores = scores / math.sqrt(hidden.size(-1))
        if padding is not None:
            scores = scores.masked_fill(padding, -torch.inf)
        weights = scores.softmax(-1)
        read = torch.bmm(weights.unsqueeze(1), evidence).squeeze(1)
        return self.combine(words, hidden, read), last[0]

    def forward(self, word, state, evidence):
        state = self.sequence(word, state)
        weights = (evidence @ self.query(state) / math.sqrt(state.numel())).softmax(0)
        return (
            self.combine(word, state, weights @ evidence),
            state,
            weights,
        )


class Learner(nn.Module):
    def __init__(self, memory, *, blocks=None, width=32, devices=("cpu",), lr=0.05, architecture=None, history_limit=64, anchor_limit=24, history_heads=1):
        super().__init__()
        self.engine = "auto"
        self.memory = memory
        self.db = memory.frequency.guard
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS decoder (id INTEGER PRIMARY KEY, data BLOB)"
        )
        from .checkpoint import load
        saved, self._checkpoint_signature = load(self.db)
        self.architecture = saved.get("architecture", "r5" if saved else architecture or "r5")
        if architecture is not None and architecture != self.architecture:
            raise ValueError("Checkpoint architecture does not match; initialize a fresh DB")
        if self.architecture not in ("r5", "graph_gru_v3"):
            raise ValueError("Unsupported integrated decoder architecture")
        self.modern = self.architecture == "graph_gru_v3"
        self.history_limit = saved.get("history_limit", history_limit)
        self.anchor_limit = saved.get("anchor_limit", anchor_limit)
        if any(type(v) is not int or v < 1 for v in (self.history_limit, self.anchor_limit)):
            raise ValueError("Invalid context limits")
        self.optimizer_steps = saved.get("optimizer_steps", 0)
        self.trained_targets = saved.get("trained_targets", 0)
        self.r6_weighted = saved.get("r6_weighted", False)
        self.enhanced = enabled(self.db)
        if saved and saved.get("reasoning_version", 0) != int(self.enhanced):
            raise ValueError("Decoder and reasoning ledger versions disagree")
        old_depth = saved.get("depth", 0)
        depth = old_depth if blocks is None else blocks
        if depth < max(old_depth, 1) or not devices or len(devices) > depth:
            raise ValueError(
                "Choose a positive depth covering every device and all saved blocks"
            )
        self.devices = tuple(devices)
        self.width = saved.get("width", width)
        if self.width < 32:
            raise ValueError("Minimum feature width is 32")
        self.history_heads = saved.get("history_heads", 1 if saved else history_heads)
        if type(self.history_heads) is not int or self.history_heads < 1 or self.width % self.history_heads:
            raise ValueError("History heads must divide decoder width")
        # Preserve the forward pass of older checkpoints on reload.
        self.prefix_contrast = saved.get("prefix_contrast",
                                         not saved and self.modern and self.history_heads > 1)
        self.lr = saved.get("lr", lr)
        self.last_id = self.db.execute(
            "SELECT coalesce(max(id),0) FROM words"
        ).fetchone()[0]
        capacity = saved.get("capacity", max(64, self.last_id + 1))
        self.words = nn.Embedding(capacity, self.width, device=devices[0])
        nn.init.normal_(self.words.weight, std=0.1)
        self.xyz = nn.Linear(3, self.width, bias=False, device=devices[0])
        self.blocks = nn.ModuleList(
            Block(self.width, self.modern).to(devices[i * len(devices) // depth])
            for i in range(depth)
        )
        self.spelling = Spelling().to(devices[0])
        self.history_gain = nn.Parameter(self.words.weight.new_full((), (.4 if self.history_heads>1 else .1) if self.modern else 0.))
        if self.modern:
            self.surface_project = nn.Linear(32, self.width, bias=False, device=devices[0])
            self.spelling_project = nn.Linear(self.width, 32, bias=False, device=devices[0])
            self.history_query = nn.Linear(self.width, self.width, bias=False, device=devices[0])
            self.history_gate = nn.Linear(2 * self.width, self.width, device=devices[0])
        self.spelling_ready = saved.get("spelling_ready", False)
        if self.enhanced:
            self.reasoner = Adapter().to(devices[0])
        if saved:
            if self.enhanced:
                # Preserve Part 1 rows verbatim. Only append the six new relations.
                for key in (
                    "reasoner.relation.weight",
                    "reasoner.predicate.weight",
                    "reasoner.predicate.bias",
                ):
                    old = saved["weights"][key]
                    dest = self.state_dict()[key]
                    if old.shape[0] == 10 and old.shape != dest.shape:
                        if old.shape[1:] != dest.shape[1:]:
                            raise ValueError("Incompatible relation dimensions")
                        expanded = dest.detach().cpu().clone()
                        expanded[:10].copy_(old)
                        saved["weights"][key] = expanded
            missing, extra = self.load_state_dict(saved["weights"], strict=False)
            expected = {
                k
                for k in self.state_dict()
                if k.startswith("blocks.") and int(k.split(".")[1]) >= old_depth
            }
            if "spelling_ready" not in saved:
                expected.update(
                    k for k in self.state_dict() if k.startswith("spelling.")
                )
            if "history_gain" not in saved["weights"]:
                expected.add("history_gain")
            if set(missing) != expected or extra:
                raise ValueError("Incompatible checkpoint")
            for block in self.blocks[old_depth:]:
                block.gain.data.zero_()
        self.ensure_capacity(self.last_id)
        self.optimizer = self._make_optimizer()
        if self.modern and saved.get("optimizer") is not None:
            self.optimizer.load_state_dict(saved["optimizer"])

    def _make_optimizer(self):
        if self.modern:
            return torch.optim.AdamW(self.parameters(), lr=self.lr, betas=(.9,.95), weight_decay=.01)
        return torch.optim.SGD(self.parameters(), lr=self.lr)

    def upgrade(self):
        """Explicitly upgrade a disposable copy with the original model already loaded."""
        if self.modern:raise RuntimeError("R5 conversion is not used for fresh Graph GRU v3")
        if self.enhanced or not self.db.in_transaction or not enabled(self.db):
            raise RuntimeError("Initialize reasoning schema on a legacy copy first")
        self.enhanced = True
        self.reasoner = Adapter().to(self.devices[0])
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)
        self.save()

    @torch.no_grad()
    def ensure_capacity(self, word_id):
        old = self.words
        if word_id < old.num_embeddings:
            return
        self.words = nn.Embedding(
            max(word_id + 1, 2 * old.num_embeddings),
            self.width,
            device=old.weight.device,
        )
        generator = torch.Generator(device=old.weight.device).manual_seed(
            old.num_embeddings
        )
        self.words.weight.normal_(std=0.1, generator=generator)
        self.words.weight[: old.num_embeddings].copy_(old.weight)
        if hasattr(self, "optimizer"):
            if not self.modern:
                self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)
            else:
                # Grow the tied embedding without dropping Adam's accumulated state.
                for group in self.optimizer.param_groups:
                    group["params"] = [self.words.weight if p is old.weight else p for p in group["params"]]
                previous = self.optimizer.state.pop(old.weight, {})
                if previous:
                    state = {}
                    for k, value in previous.items():
                        if torch.is_tensor(value) and value.shape == old.weight.shape:
                            expanded = value.new_zeros(self.words.weight.shape)
                            expanded[:old.num_embeddings].copy_(value)
                            state[k] = expanded
                        else:
                            state[k] = value
                    self.optimizer.state[self.words.weight] = state

    @torch.no_grad()
    def widen(self):
        """Double capacity. Embed the old function in the first half of each layer."""
        if self.modern:
            raise RuntimeError("Choose Graph GRU v3 width at fresh initialization; widening neural geometry is not in-place compatible")
        d = self.width
        w = 2 * d
        words = nn.Embedding(
            self.words.num_embeddings, w, device=self.words.weight.device
        )
        words.weight.zero_()
        words.weight[:, :d].copy_(self.words.weight)
        xyz = nn.Linear(3, w, bias=False, device=words.weight.device)
        xyz.weight[:d].copy_(self.xyz.weight)
        blocks = nn.ModuleList()
        for old in self.blocks:
            new = Block(w).to(old.gain.device)
            new.gain.copy_(old.gain)
            for name, param in old.sequence.named_parameters():
                dest = getattr(new.sequence, name)
                for i in range(3):
                    section = dest[i * w : i * w + d]
                    original = param[i * d : (i + 1) * d]
                    if param.ndim == 2:
                        section.zero_()
                        section[:, :d].copy_(original)
                    else:
                        section.copy_(original)
            new.query.weight[:d].zero_()
            new.query.weight[:d, :d].copy_(math.sqrt(2) * old.query.weight)
            new.query.weight[d:].zero_()
            new.mix[0].weight[:d].zero_()
            new.mix[0].weight[:d, :d].copy_(old.mix[0].weight[:, :d])
            new.mix[0].weight[:d, w : w + d].copy_(old.mix[0].weight[:, d:])
            new.mix[0].bias[:d].copy_(old.mix[0].bias[:d])
            blocks.append(new)
        self.width, self.words, self.xyz, self.blocks = w, words, xyz, blocks
        self.optimizer = torch.optim.SGD(self.parameters(), lr=self.lr)

    def save(self):
        from .checkpoint import save
        payload = dict(reasoning_version=int(self.enhanced),
            depth=len(self.blocks), width=self.width, capacity=self.words.num_embeddings,
            lr=self.lr, spelling_ready=self.spelling_ready, weights=self.state_dict())
        if self.modern:
            payload.update(architecture=self.architecture, optimizer=self.optimizer.state_dict(),
                           optimizer_steps=self.optimizer_steps, trained_targets=self.trained_targets,
                           history_limit=self.history_limit, anchor_limit=self.anchor_limit, history_heads=self.history_heads,
                           r6_weighted=self.r6_weighted,prefix_contrast=self.prefix_contrast)
        self._checkpoint_signature = save(self.db,payload,self._checkpoint_signature,modern=self.modern)

    def info(self):
        return dict(architecture=self.architecture, width=self.width, blocks=len(self.blocks),
                    parameters=sum(p.numel() for p in self.parameters()), vocabulary=self.last_id,
                    capacity=self.words.num_embeddings, optimizer_steps=self.optimizer_steps,
                    trained_targets=self.trained_targets, history_limit=self.history_limit,
                    anchor_limit=self.anchor_limit, history_heads=self.history_heads, weight_aware=self.r6_weighted,
                    prefix_contrast=self.prefix_contrast,decoder_table="decoder", optimizer="AdamW" if self.modern else "SGD")

    def advance_anchors(self,anchors,source):
        if not source:return anchors
        if not self.modern:return (*anchors,source) if source not in anchors else anchors
        return (*tuple(x for x in anchors if x!=source),source)[-self.anchor_limit:]

    def keep_history(self,history,new):
        values=(*history,*(new if isinstance(new,(tuple,list)) else (new,)))
        if not self.modern or len(values) <= self.history_limit:
            return values
        # Retain a small prefix for instruction cues, and a sliding recent tail.
        prefix = min(8, self.history_limit // 8) if self.history_heads > 1 else 0
        return values[:prefix] + values[-(self.history_limit-prefix):]

    def history_feature(self,state):
        return state if self.modern else state[:32]

    def surface_features(self,encoded):
        return self.surface_project(encoded) if self.modern else F.pad(encoded,(0,self.width-32))

    def attend_history(self,word,occurrences):
        if not occurrences:return word
        past=torch.stack(occurrences)
        if self.modern:
            heads = self.history_heads
            if heads == 1:
                scores=past @ self.history_query(word) / math.sqrt(self.width)
                recalled=scores.softmax(0) @ past
            else:
                # Independent feature subspaces with no additional decoder.
                size = self.width // heads
                keys = past.reshape(-1,heads,size).transpose(0,1)
                query = self.history_query(word).reshape(heads,size,1)
                scores = torch.bmm(keys,query)/math.sqrt(size)
                recalled = torch.bmm(scores.softmax(1).transpose(1,2),keys).reshape(-1)
            gate=torch.sigmoid(self.history_gate(torch.cat((word,recalled))))
            if heads > 1:
                out=word+self.history_gain*(gate*recalled+(1-gate)*past[-1])
                if self.prefix_contrast and len(occurrences)>8:
                    # Common repeated content otherwise drowns out the initial
                    # instruction. Contrast the opening states with the causal
                    # history mean, sharing the learned gain and the same GRU.
                    cue=past[:4].mean(0)-past.mean(0)
                    out=out+self.history_gain*F.layer_norm(cue,(self.width,))
                return out
            return word+self.history_gain*gate*recalled
        scores=past @ word[:32] / math.sqrt(32)
        recalled=scores.softmax(0) @ past
        if self.width!=32:recalled=F.pad(recalled,(0,self.width-32))
        word=word+self.history_gain*recalled
        return self.reasoner.attend(word,past) if self.enhanced else word

    @torch.no_grad()
    def retrieve(self, anchors, context, budget=8, *, local=False, _scores=None):
        if not anchors or budget <= 0:
            return []
        if getattr(self, "r6_weighted", False):
            from ..cognition.weighted import lexical_paths
            scores = _scores if _scores is not None else (self.words.weight[:self.last_id + 1] @ context).detach().cpu().numpy()
            return lexical_paths(self.memory, anchors, scores, budget=budget,
                                 depth=getattr(self, 'lexical_depth', 2))
        from bisect import bisect_right

        kinds = ("sequence", "inhibits", "bridge")
        weight = self.words.weight[: self.last_id + 1]
        sparse = local and not weight.is_cuda and self.last_id >= 4096
        # Overlap the CUDA projection with first-hop adjacency lookups.
        projected = None if sparse or _scores is not None else weight @ context
        scores = _scores

        def hop(prefixes):
            nonlocal scores
            edges, ends = [], []
            size = 0
            for nodes, relations in prefixes:
                ids, types = self.memory.retrieval_edges(nodes[-1])
                if len(ids):
                    edges.append((nodes, relations, ids, types))
                    size += len(ids)
                    ends.append(size)
            if not size:
                return []
            if scores is None:
                if projected is not None:
                    scores = projected.cpu().numpy()
                elif size > len(weight) // 3:
                    scores = (weight @ context).numpy()
            if scores is None:
                ix = torch.from_numpy(np.concatenate([e[2] for e in edges]))
                values = (weight.index_select(0, ix) @ context).detach().numpy()
            else:
                values = scores[np.concatenate([e[2] for e in edges])]
            start = 0
            for (nodes, _, ids, _), end in zip(edges, ends):
                for n in nodes:
                    values[start:end][ids == n] = -np.inf
                start = end

            # Rank this hop once. Keep cutoff ties until nodes and relations
            # break them in exactly the same order as the full path ranking.
            if size > budget:
                cut = np.partition(values, -budget)[-budget]
                indexes = np.flatnonzero(
                    values >= cut if cut > -np.inf else values > -np.inf
                )
            else:
                indexes = np.flatnonzero(values > -np.inf)

            def candidates():
                for j in (indexes.tolist() if len(indexes) <= 128 else indexes):
                    row = bisect_right(ends, j)
                    nodes, relations, ids, types = edges[row]
                    i = j - (ends[row - 1] if row else 0)
                    path = (nodes + (int(ids[i]),), relations + (kinds[types[i]],))
                    yield float(values[j]), path

            return [p for _, p in heapq.nlargest(budget, candidates())]

        first = hop([((n,), ()) for n in anchors])
        return first + hop(first)

    def spelling_context(self, states):
        if states is None:
            return self.words.weight.new_zeros(32)
        hidden=states[0][-1].to(self.words.weight.device)
        return self.spelling_project(hidden) if self.modern else hidden[:32]

    def _source_input(self, source, surface, _batch):
        if _batch is not None and source in _batch.inputs:
            word = _batch.inputs[source]
        else:
            word = (
                self.words.weight[source]
                if _batch is None
                else _batch.lookup(self.words.weight, [source])[0]
            )
            if source and self.spelling_ready and surface is None:
                surface = self.db.execute(
                    "SELECT token FROM words WHERE id=?", (source,)
                ).fetchone()[0]
            if surface and self.spelling_ready and surface not in (ASK, REPLY, END):
                if _batch is None:
                    encoded = self.spelling.encode(surface)
                else:
                    if surface not in _batch.spelling:
                        _batch.spelling[surface] = self.spelling.encode(surface)
                    encoded = _batch.spelling[surface]
                word = word + self.surface_features(encoded)
            if source:
                word = word + self.xyz(
                    word.new_tensor(self.memory.frequency.position(source))
                )
        return word

    def step(self, source, states=None, surface=None, *, _batch=None, _features=False):
        hidden, anchors, occurrences = states if states else ([], (), ())
        anchors=self.advance_anchors(anchors,source)
        word=self._source_input(source,surface,_batch)
        word=self.attend_history(word,occurrences)
        context = word if not hidden else word + hidden[0].to(word.device)
        with torch.no_grad():
            query = self.blocks[0].query(context)
            paths = (
                self.retrieve(anchors, query)
                if _batch is None
                else self.retrieve(anchors, query, local=True)
            )
        ids = [0] + [nodes[-1] for nodes, _ in paths]
        signs = [1] + [-1 if "inhibits" in kinds else 1 for _, kinds in paths]
        rows = (
            self.words.weight[ids]
            if _batch is None
            else _batch.lookup(self.words.weight, ids)
        )
        # Positive evidence needs no mask allocation or host-to-device copy.
        features = rows if -1 not in signs else rows * word.new_tensor(signs)[:, None]
        # Only block zero feeds retrieval and history. Later blocks can run
        # as a sequence once this window's causal evidence is available.
        if _batch is not None and _batch.defer_tail and len(self.blocks) > 1:
            state = hidden[0] if hidden else torch.zeros_like(word)
            word, state, attention = self.blocks[0](word, state, features)
            _batch.tail_evidence.append(features)
            return (
                word,
                ([state, *hidden[1:]], anchors, self.keep_history(occurrences,self.history_feature(state))),
                paths,
                attention,
            )
        next_states = []
        for i, block in enumerate(self.blocks):
            word = word.to(block.gain.device)
            state = hidden[i] if hidden else torch.zeros_like(word)
            word, state, attention = block(word, state, features.to(word.device))
            next_states.append(state)
        final = word.to(self.words.weight.device)
        logits = (
            final
            if _batch is not None or _features
            else self.words.weight[: self.last_id + 1] @ final
        )
        return (
            logits,
            (next_states, anchors, self.keep_history(occurrences,self.history_feature(next_states[0]))),
            paths,
            attention,
        )

    def train_record(self, raw, stream, byte, *, jsonl=False, window=32):
        """Train from UTF-8 row bytes inside the caller's cursor transaction."""
        from ..reasoning.training import train_record

        return train_record(self, raw, stream, byte, jsonl, window)

    def train_document(self, tokens, window=32, *, answer_only=False, observe=True, context_windows=1, prompt_windows=4, defer_loss=False):
        if not self.db.in_transaction or window < 1:
            raise ValueError("Training requires an active batch and a positive window")
        states = previous = lexical_anchor = pending_negative = None
        losses = []
        total = count = active = 0
        replying = not answer_only
        if any(type(n) is not int or n<1 for n in (context_windows,prompt_windows)):
            raise ValueError("Context multipliers must be positive integers")
        answer_started = False
        base = window
        if self.modern and not answer_only:
            window *= context_windows
        prompt_cap = prompt_windows*base if self.modern and answer_only else window
        # Avoid detaching a prompt in the middle of a vocabulary resize.
        # Reserve capacity only. New IDs still appear after their prediction.
        if self.modern and answer_only and observe and isinstance(tokens,(list,tuple)):
            if self.last_id + len(tokens) >= self.words.num_embeddings:
                unseen = sum(self.memory.frequency.lookup(t) is None for t in set(tokens))
                self.ensure_capacity(self.last_id + unseen)

        # Align the last prompt chunk with the first supervised answer.
        # Otherwise a REPLY exactly on a truncation boundary disconnects
        # every prompt input from the first answer loss. Production records
        # are lists. A true streaming iterator retains its online schedule.
        first_prompt = prompt_cap
        if self.modern and answer_only and isinstance(tokens,(list,tuple)) and REPLY in tokens:
            distance = tokens.index(REPLY) + 1
            if distance > prompt_cap:
                first_prompt = distance % prompt_cap or prompt_cap

        def training_limit():
            return window if answer_started else first_prompt

        def scalar(loss):
            return loss.detach() if defer_loss else loss.detach().item()

        if self.engine not in ("reference", "auto", "window", "stream"):
            raise ValueError("Unknown training engine")
        fast = self.engine in ("window", "stream") or (
            self.engine == "auto" and self.last_id >= 4096
        )
        stream = (self.engine == "stream" and (self.modern or (self.enhanced and self.width == 32))
                  and self.words.weight.dtype == torch.float32)
        window_type = Window
        if stream:
            from .stream import StreamWindow
            window_type = StreamWindow
        batch = window_type() if fast else None
        previous_surface = None

        def update():
            nonlocal batch, total, states, active, first_prompt
            first_prompt = prompt_cap
            self.optimizer.zero_grad(set_to_none=True)
            if batch is None:
                parts=[x for x in losses if x is not None]
                value=torch.stack(parts).sum() if parts else None
                if value is not None:(value/max(1,active)).backward()
            else:
                if stream:
                    states = batch.finish(self, states)
                else:
                    batch.flush_tail(self.blocks, states)
                value = batch.objective(self.words.weight, losses)
                if value is not None:
                    (value / max(1,active)).backward()
                    batch.merge(self.words.weight)
                    total += scalar(value)
                batch = window_type()
            if active:
                nn.utils.clip_grad_norm_(self.parameters(), 1.0, error_if_nonfinite=True)
                self.optimizer.step()
                self.optimizer_steps += 1
                self.trained_targets += active
            active=0
            losses.clear()
            if states is None:
                return None
            hidden, anchors, occurrences = states
            return (
                [state.detach() for state in hidden],
                anchors,
                tuple(x.detach() for x in occurrences),
            )

        def scheduled_tokens():
            # Only independent input features are batched. Token registration,
            # retrieval, evidence and optimizer steps stay strictly sequential.
            from itertools import islice

            iterator = iter(tokens)
            while True:
                # Preserve the ordinary feature batch size until the actual
                # prompt extension crosses a normal window boundary.
                remaining = min(window,training_limit()) - len(losses)
                if remaining <= 0:
                    remaining = training_limit() - len(losses)
                chunk = list(islice(iterator, min(64, remaining)))
                if not chunk:
                    return
                if self.spelling_ready:
                    surfaces = [previous_surface, *chunk[:-1]]
                    words = dict.fromkeys(
                        s for s in surfaces if s and s not in (ASK, REPLY, END)
                        and s not in batch.spelling
                    )
                    if len(words) > 1:
                        batch.spelling.update(self.spelling.encode_many(words))
                        batch.prime_inputs(self, words)
                # A capacity expansion can end a window early. update() replaces
                # batch, so remaining tokens then use fresh single-word lookups.
                yield from chunk

        for token in scheduled_tokens() if fast else tokens:
            target = self.memory.frequency.lookup(token)
            if target is None and not observe:raise ValueError("Replay must use previously registered tokens")
            if (
                target is None
                and self.last_id + 1 >= self.words.num_embeddings
                and losses
            ):
                states = update()
            if target is None:
                self.ensure_capacity(self.last_id + 1)
            # With a supervised response the target is a labelled class. Keep
            # its identity out of retrieval and the hidden state, then allow
            # the loss to train that class on its very first occurrence.
            first_label = self.modern and answer_only and replying and target is None and previous is not None
            if previous is not None:
                if batch is None:
                    if first_label:
                        hidden, states, _, _ = self.step(previous, states, _features=True)
                        loss = None
                    else:
                        logits, states, _, _ = self.step(previous, states)
                        loss = F.cross_entropy(logits[None], logits.new_tensor([target or 0], dtype=torch.long)) if replying else None
                    losses.append(loss)
                    if loss is not None:total += scalar(loss)
                elif stream:
                    word = self._source_input(previous, previous_surface, batch)
                    batch.queue(word, previous, target, self.last_id + 1, supervise=replying)
                    losses.append(None)
                else:
                    hidden, states, _, _ = self.step(
                        previous, states, previous_surface, _batch=batch
                    )
                    batch.predict(hidden, target or 0, self.last_id + 1, supervise=replying)
                    losses.append(None)
                if replying:
                    count += 1
                    active += 1
                    answer_started = True
            if target is None:
                # Unknown targets require the exact previous vocabulary and
                # final-layer context before their spelling and registration.
                if stream:
                    states = batch.finish(self, states)
                if replying and token not in (ASK, REPLY, END):
                    # The spelling objective reads the current final layer.
                    if batch is not None and not stream:
                        batch.flush_tail(self.blocks, states)
                    spelling_loss = self.spelling.loss(
                        token, self.spelling_context(states)
                    )
                    if previous is None:
                        losses.append(spelling_loss)
                        if batch is None:
                            total += scalar(spelling_loss)
                        count += 1;active += 1
                    else:
                        losses[-1] = (
                            spelling_loss
                            if batch is not None or first_label
                            else losses[-1] + spelling_loss
                        )
                        if batch is None:
                            total += scalar(spelling_loss)
                    self.spelling_ready = True
                target = self.memory.frequency.encode([token])[0]
                self.last_id = target
                if first_label:
                    if batch is None:
                        logits = self.words.weight[:target+1] @ hidden
                        ce = F.cross_entropy(logits[None],logits.new_tensor([target],dtype=torch.long))
                        losses[-1] = ce if losses[-1] is None else losses[-1] + ce
                        total += scalar(ce)
                    else:
                        batch.targets[-1] = target
                        batch.sizes[-1] = target+1
            if observe and previous is not None:
                if stream:
                    batch.observe(self.memory, previous, target)
                else:
                    self.memory.observe(previous, target)
            normalized = token.casefold()
            if normalized in ("not", "never", "nahi", "nahin", "नहीं"):
                pending_negative = lexical_anchor
            elif not any(char.isalnum() for char in token) or token in (
                END,
                ASK,
                REPLY,
            ):
                lexical_anchor = pending_negative = None
            elif normalized not in (
                "do",
                "does",
                "did",
                "is",
                "are",
                "was",
                "were",
                "can",
            ):
                if observe and pending_negative is not None:
                    if stream:
                        batch.observe(self.memory, pending_negative, target, "inhibits")
                    else:
                        self.memory.link(pending_negative, target, "inhibits")
                lexical_anchor, pending_negative = target, None
            previous = target
            previous_surface = token
            if answer_only and token == REPLY:replying=True
            # The first answer target may return the extended window to
            # its ordinary limit; >= handles this transition correctly.
            if len(losses) >= training_limit():
                states = update()
        if losses:
            update()
        return total, count
