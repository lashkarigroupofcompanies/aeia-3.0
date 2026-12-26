# ARIA 3.0 — Learning-focused final audit (26 December 2026)

This is an incremental refinement of the existing ARIA 3.0 single graph-connected GRU,
not a new architecture/version. Three independent reviewers examined the decoder,
continual training, and reasoning; the main review integrated and tested the changes.
The original ARIA 2.0 source and 11-dataset database were not edited. All evaluation
databases are disposable and the production db folder remains empty.

## Learning changes

1. Fractional replay credit: the old int(batch_length * replay_rate) silently suppressed
   replay in small batches. New persisted eligible-record accounting triggers rehearsal
   across committed transactions. At 0.10 and batch_rows=1, the tenth eligible record
   requests one replay, including through a stop/resume. No replay work queues without
   bounds; the existing 64-replay-per-transaction cap remains.
2. Balanced rehearsal: the bounded 2,048-unique-record replay reservoir preserves
   rare dataset streams with max-min fair quotas instead of globally truncating by hash.
   Earlier streams receive most sample opportunities; approximately one fifth can
   revisit current-stream history when available. Replay updates only the one neural
   decoder, not duplicate lexical or semantic evidence. This is stream balance, not
   a guarantee of class balance, retention, or unbiased samples.
3. Prompt-aware QA learning: ordinary 32-token training windows extend the first
   unsupervised QA segment to at most 128 predictions when needed. Answer supervision
   can propagate to earlier question features. Short QA, ordinary text, and legacy R5
   behavior remain unchanged. Extremely long prompts and vocabulary expansion can
   still truncate gradients. All three engines passed a contextual-gradient parity
   test; memory cost increases for long QA prompts.
4. Trusted sentence provenance: manifest source identity is preserved; copies of
   the same source cannot impersonate independent confirming sources.
5. Novel-entity QA: trusted exact multilingual tokenized question masks with at
   least two distinct canonical teaching subjects can acquire a new subject in one
   row. Only unique matches pass; low-trust, ambiguous, duplicate teaching and
   cross-scope patterns do not. No generalized translation claim. The search is
   indexed and bounded to 48 question tokens, 12 slot tokens.
6. Proof completeness: a partially explored single-value proof must abstain
   with budget/limit rather than pronounce a winner; full competing alternatives
   produce ambiguous. This is conservative bounded inference, not unrestricted logic.
7. Training policy: requested neural window and engine are bound per registered
   joint stream; actual batch strategy, window and OOM retry count are committed
   with training. Reuse the same settings when resuming.
8. Inference guard: ARIA3 generation/language evaluation accepts only the single
   graph_gru_v3 checkpoint, rejects R5 and the removed experimental Transformer,
   and reads one consistent database transaction. On rollback-journal SQLite,
   a concurrently training writer can wait for a reader to finish.

## Controlled continual-learning experiment

Run `python -B experiments/continual_learning_probe.py` (see script options).
Actual report: `experiments/continual_learning_probe.json`.

Common A baseline: 128 synthetic repetitive QA rows, plus three single-exposure
typed facts. Copy the disposable checkpoint; apply the same 96 new QA rows and
two typed facts. Compare replay off with .25 replay. The latter performed 22 real
neural rehearsals.

| Score | Before B | Replay off | Replay .25 |
|---|---:|---:|---:|
| Old exact neural responses | 2/2 | 0/2 | 1/2 |
| Old unseen paraphrases | 1/2 | 0/2 | 0/2 |
| Old trained-target NLL | 0.000164 | 7.157 | 1.230 |
| New exact neural responses | 0/2 | 2/2 | 2/2 |
| Unaffected old graph facts | 2/2 | 2/2 | 2/2 |
| New one-shot graph fact | — | 1/1 | 1/1 |
| Conflicting location abstention | — | yes | yes |

Both arms have 229 semantic assertion rows: rehearsal did not duplicate evidence.
This tiny single-seed experiment tests memorization and forgetting, not broad
intelligence; unseen paraphrase retention still failed. Do not present its machine
timing as a performance improvement. Actual Kaggle throughput, default compact
decoder speed, long-term neural retention and small-LLM superiority remain unproven.

## Research context and next experiment

Online continual learning with imbalanced streams motivates balanced replay:
Chrysakis & Moens, ICML 2020, https://proceedings.mlr.press/v119/chrysakis20a.html .
CLUTRR illustrates held-out combinations of relationships and noise robustness
for systematic reasoning evaluation: Sinha et al., EMNLP 2019,
https://aclanthology.org/D19-1458/ .

Use the next real training run to compare against a small language model with the
same data order, held-out queries, compute budget and parameter accounting. Track
one-shot fact acquisition, old knowledge retention, held-out rule composition,
new and old paraphrases, ambiguity, multilingual generalization, CPU/GPU throughput,
memory and checkpoint size at each dataset boundary. Intelligence does not follow
automatically from easy incremental storage. No benchmark answers should enter
training or replay. Feelings and consciousness simulation are not part of ARIA.

## Final validation

Combined production-source regression: 146 tests, 142 passed, four CUDA-only skipped, zero failures. See experiments/continual_learning_full_tests.log.
