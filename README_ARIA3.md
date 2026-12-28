# ARIA 3.0 — R6 / Single Graph GRU

26 December 2026. Fresh training release candidate. The original ARIA 2.0 code and
11-dataset production checkpoint remain unchanged. There is no production database
in the ARIA 3.0 db directory. The historical migrated checkpoint, demo checkpoint,
discarded Transformer experiment and pre-GRU results are preserved under:
D:\aira architechure\ARIA 2.0\R5-Research-History\ARIA3-migration-experiments

## Architecture

ARIA is one graph-based continual-learning system with one active neural language
decoder (graph_gru_v3, the evolved original Learner/GRU). Its shared SQLite database
holds token nodes, weighted edges, typed relations, evidence, rule examples and
induced rules, aliases, scope/version/qualifiers, revision and confidence data,
learning priorities, stream cursors and the single decoder checkpoint. Decoder
checkpoint chunks are storage records for one model, NOT independent decoders.
The learned graph evidence is fed into the recurrent blocks through gates;
the language model learns answer tokens and general text. The same model is restored
for neural generation. Its trainable surface/spelling projection, residual
feed-forward layer, layer normalization and bounded recurrent history improve
context capacity over R5. AdamW moments and the model's vocabulary grow and persist.
No Transformer, independent language model, feelings, or simulated consciousness.

The verified semantic route deliberately abstains rather than treating a generated
sentence as truth. Neural generation is explicitly unverified. Typed fact/rule learning
can be immediate, while neural language fluency requires training. Graph durability
does not imply neural immunity to catastrophic forgetting. Replay now retains all distinct eligible payloads by default and updates the neural model only. See Adaptive_Evidence.md for storage costs, score changes and resume settings.

## Start fresh

Run from the ARIA 3.0 folder. Install the same Python/PyTorch environment as R5;
see requirements-r5.txt. Only initialize once. Existing paths are never overwritten.

```powershell
python -B aria3.py --db db/aria_3_fresh.db init --profile compact
python -B aria3.py --db db/aria_3_fresh.db decoder-info
python -B aria3.py --db db/aria_3_fresh.db train path/to/real_manifest.json --devices auto --engine stream --batch-rows 512
```

The fresh geometry profiles are tiny (32 wide, 2 blocks), compact (64, 3),
balanced (128, 4), wide (256, 6), with explicit --width / --blocks overrides.
The model's parameter count depends on geometry and vocabulary capacity; there
is no automatic claim of 200 million parameters. Geometry is chosen at initialization.
A larger geometry increases training cost. Start with compact or choose another
profile deliberately. Use --devices cpu for CPU or auto to select up to two CUDA GPUs.
CUDA performance must be measured in the actual Kaggle environment.

On Kaggle, use the same commands with --db /kaggle/working/aria_3_fresh.db and an
absolute manifest path. Prepare the manifests before running. Keep the old R5
notebook/DB separate: run.py, resume.py, kaggle_fast.py and kaggle_part1.py
are preserved only for ARIA 2.0 regression and historical reproduction, and are NOT
the ARIA 3.0 train commands. Existing ARIA3 checkpoints are rejected by the R5
run/resume/fast entrypoints.

## Datasets, resume and inference

Use examples/aria3_manifest.json as a schema example, not as the final dataset
selection. Each entry has path, unique name, kind, scope and source trust.
Paths are absolute or relative to the manifest. Text is newline-delimited UTF-8;
structured data is JSON Lines. Keep held-out validation/test files independent.
Typed record kinds include facts, nodes, predicates, QA, passages, declarative
sentences, rule examples/rules, aliases, contrasts, concepts, skills/trials and
feedback. A mixed stream declares a type per record. Graph assertions preserve source,
trust, polarity, time/version, relation cardinality, qualifiers and scope. Free-form
text extraction is conservative; not every sentence becomes a verified fact.
The trust threshold is a research policy, not a calibrated probability.

Joint mode is the default for text, passage, QA and mixed records. QA trains
only answer/boundary targets; context still participates in the graph and neural
computation. Typed rule/fact-only streams and --semantic-only use the semantic
learning path without neural updates. Do not switch a committed stream's mode,
trust, scope, content or replay/batch policy. Append new streams to continue.
Rerun the exact same manifest and train command to resume. Checkpoint, graph,
cursor and evidence changes are committed atomically. --limit-rows N pauses
at a committed boundary. --weight-aware is an optional lexical-ranking
experiment, not the default (evaluate throughput and accuracy before enabling).

```powershell
python -B aria3.py --db db/aria_3_fresh.db ask "What is 13 + 29?"
python -B aria3.py --db db/aria_3_fresh.db ask "What is the capital of France?"
python -B aria3.py --db db/aria_3_fresh.db generate "What is the capital of France?" --question
python -B aria3.py --db db/aria_3_fresh.db evaluate heldout_reasoning.jsonl --items
python -B aria3.py --db db/aria_3_fresh.db evaluate-language heldout_qa.jsonl --kind qa
python -B aria3.py --db db/aria_3_fresh.db review
python -B aria3.py --db db/aria_3_fresh.db audit
```

ask is strict graph-grounded evidence/proof. generate runs the sole GRU, not a
second decoder. Arithmetic/conditional/sequence/common-sense structures have
bounded operators and reusable rule-example induction. Multilingual QA can
learn supported routing, aliases and patterns. Conflicting single-value
assertions retain provenance, weigh independent sources and abstain when the
evidence is insufficient; valid multi-value relationships retain multiple values.
These mechanisms are not proof of unrestricted reasoning or fluency in every
language. Use held-out evaluations after training.

## Verification

```powershell
python -B -m unittest discover -s tests -v
python -B experiments/graph_gru_pilot.py --rounds 24
```

Full local regression: 127 tests, 123 pass, four CUDA-only skips. Tests include
legacy R5 compatibility, conflict handling, learned rules and counterexamples,
held-out transfer, atomic resume, one-shot structured acquisition, single decoder
checkpoint, corruption detection, optimizer-state growth, bounded history and
stream/reference agreement. Separate smoke tests exercised fresh initialization,
joint train, model restoration, generation and read-only language evaluation.

The small CPU pilot uses two synthetic QA pairs, not real general-knowledge data.
After 48 repeated rows, supervised target loss falls from 2.4436 to 0.5307 and
exact generated responses improve from 0/2 to 1/2. This verifies learning activity
but does NOT demonstrate reliable neural question discrimination or generalization.
A longer 240-row repeated-example probe learns both exact responses (2/2), with loss 0.0000037, but only 1/2 paraphrases and increased paraphrase loss. This is evidence of memorization and overfitting, not generalization. See experiments/graph_gru_pilot.json, graph_gru_pilot_long.json and graph_gru_full_tests.log. Earlier migration
evaluation and older speed values predate this decoder; see the archive rather
than treating them as current performance. Neither small-LLM superiority, real
GPU throughput nor lifelong neural retention has been established.

## Matched tiny CPU timing

Three warmed 48-row text trials per model (same 32-wide, two-block geometry, 372 targets per trial): median R5 21.53 rows/s (44,068 parameters), graph GRU v3 21.14 rows/s (61,894 parameters), 1.8% lower median. Timing includes a checkpoint, excludes full manifest ingestion, and is subject to variable machine load. The default 64-wide profile and Kaggle GPU throughput have not been benchmarked. See experiments/graph_gru_speed.json.

## Final continual-learning audit

See CONTINUAL_LEARNING_AUDIT.md for the eight integrated learning/reasoning improvements, sequential replay experiment, and remaining limitations. Combined regression after improvements: 146 tests, 142 passed, four CUDA-only skipped, zero failures. Results: experiments/continual_learning_full_tests.log and continual_learning_probe.json. Same single graph_gru_v3 and fresh DB workflow.
