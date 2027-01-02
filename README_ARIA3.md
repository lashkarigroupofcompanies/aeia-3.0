# ARIA 3.0 joint learning

Use `aria3.py` or `kaggle_fast.py`. The model has one `graph_gru_v3` decoder. The lexical graph, scoped evidence, learned rules, replay records, decoder weights, AdamW state and stream offsets share one SQLite database. The checkpoint may occupy several rows. The historical scripts are retained for compatibility tests.

## Kaggle quick start

Import `ARIA3_Kaggle_Joint.ipynb` and attach this release as a Kaggle input. The notebook can use the extracted project or the original ZIP. Start with **smoke** to exercise the whole runner on a private temporary database. The notebook also supports **resume** and **fresh**. Set the manifest and checkpoint paths in its first cell. The original checkpoint may be read-only. Supply an unused working filename when restoring an input checkpoint.

On a CPU or GPU, the example exercises the single GRU, rule learning, checkpoint and query paths. A separate disposable probe checks whether a verified correction improves the decoder score for a later word. Use the notebook and ZIP from the same release. The two engine timings in smoke mode use only eight rows. Set HELDOUT to a separate text file for the longer comparison using your manifest. The comparison uses fresh temporary models, up to 1,024 rows, batches of 512 and 10% replay. It reports the actual history heads, retries, target throughput and peak CUDA allocation. Its vocabulary and memory load may differ substantially from a large resumed run. Choose the same engine as the committed stream to continue training.

The included `demo/joint_example.db` is a tiny example for trying inference. Keep this file separate from a real training run. See `RESULTS.md` for test data, limitations and the measurements behind this release.

## Run the small example

Use Python with NumPy and PyTorch. Run from the extracted project directory. Numba is optional. Use new output names.

```bash
python -B kaggle_fast.py --db demo.db --init --profile tiny --manifest examples/aria3_learning_manifest.json --devices cpu --backup demo_snapshot.db
python -B aria3.py --db demo.db evaluate examples/aria3_learning_test.jsonl --items
python -B aria3.py --db demo.db ask '{"subject":"Demo sender","relation":"sends_to"}' --json --scope demo --hybrid
python -B aria3.py --db demo.db decoder-info
python -B aria3.py --db demo.db audit
```

The two training demonstrations teach a relation chain. A third sender has premise facts only. The evaluation expects the correct destination for that sender and abstention for a stranger. Use `examples/aria3_manifest.json` on a separate fresh database for the earlier five-stream example.

## Resume an existing Kaggle run

Keep a verified original checkpoint. Put a writable copy and its original manifest in the working directory, and keep the registered datasets accessible. The manifest must preserve its registered prefix, including names, file bytes, scope, trust, source and language mode. Additional streams can be appended. The trainer checks the committed byte offset before each batch. A completed stream is skipped. A partial stream must retain its original window, engine, batch size and replay rate. An omitted engine inherits the active stream's stored value. Use the following settings for the inspected R7 configuration.

```bash
python -B kaggle_fast.py --db /kaggle/working/ARIA3_R7.db --manifest /kaggle/working/aria3_training_manifest.json --devices auto --engine stream --batch-rows 512 --window 32 --replay-rate 0.10 --threads 1
```

For a mounted input, the following command verifies a snapshot before starting. Drop `--resume-from` on subsequent runs. The command refuses to replace the working file or a previous backup.

```bash
python -B kaggle_fast.py --resume-from /kaggle/input/my-checkpoint/ARIA3_R7.db --db /kaggle/working/ARIA3_R7.db --manifest /kaggle/working/aria3_training_manifest.json --engine stream --devices auto --backup /kaggle/working/r7_updated_01.db
```

Use `--init` to allow creation of a missing database. Omit it when resuming. Use `--backup NEW.db` to save a separate verified SQLite snapshot. The first upgraded joint batch adds supervision and context-policy tables. New learning applies from the next committed offset and old records are available through replay. Previously processed raw lines are not retroactively paired or reclassified. The new learning settings lock on first use for each stream. The first new assistant line after an old checkpoint cannot be paired if the old trainer did not persist the preceding prompt.

Fresh models use four history heads where width permits. Existing checkpoints keep their saved geometry and legacy checkpoints without this setting retain one history head. Fresh profiles are tiny (width 32, two blocks), compact (64, three), balanced (128, four) and wide (256, six). `aria3.py init` also supports `--width`, `--blocks`, `--history`, `--history-heads`, `--anchors`, `--lr` and `--seed`. A head count must divide width. The Kaggle runner rejects a requested head count that differs from a restored checkpoint. Fresh training defaults to the window engine.

## Dataset contract

Input is newline-delimited UTF-8. Use a JSON list of manifest objects with `path`, `kind` and optionally `name`, `scope`, `source`, `trust`, `language_mode` and `split`. Paths are absolute or relative to the manifest. Only training splits are admitted. Use different files and independently separated entities, combinations and prompts for evaluation. The digest guard detects identical files only.

| Format | Training behavior |
| --- | --- |
| text | Next-token and spelling training. Adjacent User, Human, Prompter or Question lines followed by Assistant or Answer become supervised turns. Blank or intervening lines cancel pairing. Explicit single-line pairs and recognizable instruction JSON are also supported. |
| instruction | JSONL with instruction/input/output, prompt/completion, prompt/response, question/answer or role/content messages. The final assistant response is the target. Prior turns are context. |
| qa | Question/answer supervision with optional subject, relation and direction. Set semantic to false for language-only examples. |
| mixed | One typed JSON object per line, including passage, fact, sentence, QA, emotion, rule, rule_example, sequence_example, feedback and evidence_review. |
| fact and sentence | Eligible typed evidence uses shared word embeddings and the GRU query projection. The objective handles singleton and multiple valid labels. |
| rule and rule_example | The existing RuleBank induces, verifies and revokes programs. Accepted simple chains teach a signed ordered path representation. Ground demonstrations train answer prediction with their premises. Distinct positive examples wait in SQLite until acceptance, including across restarts. |
| sequence_example | Accepted, unambiguous family predictions train completion for demonstrated prefixes. The exact sequence solver remains finite. |
| emotion | Trusted labelled excerpts train emotion classification as a prompt. Evidence strength reflects the supplied intensity. Zero intensity contributes no positive signal. Labels represent annotations. |
| feedback | A trusted feedback row must match a unique current answer from independent verified evidence in the same scope. Unconfirmed reports stay queued. Fresh trusted joint reports are retried when new eligible evidence with the expected value arrives. The original reviewer stays attached to the report. |
| evidence_review | Independent review affects evidence weighting and can enable or block weak training. The original provenance is retained. |

Plain prose stays observed. Explicit QA labels, reviewed observations or observations supported by distinct source IDs may give a lower-weight signal. Source independence depends on honest manifest identities. Default trust is 0.65. Reserve trust of at least 0.8 for curated data. Never elevate a raw corpus just to trigger a feature. Declaring `language_mode` as `semantic` or passing `--semantic-only` keeps a stream graph-only. Typed facts and rules participate in joint learning by default on new streams. Historical graph-only streams keep their previous mode when declared auto.

## Learning and inference

The default base window of 32 gives up to 64 steps of text credit and 256 prompt steps under the default multipliers of 2 and 8. Answer updates use the base window. Use `--context-windows` and `--prompt-windows` to tune the memory tradeoff. Truncation, vocabulary growth and available memory still bound these paths. History attention preserves a small initial prefix plus recent states on fresh multi-head models. These models also contrast the first four hidden states with the average of the available past after eight positions, using a normalized residual and a learned gain. Existing checkpoints keep their original forward pass. Production QA lists align the last differentiable prompt window with the first answer. A streaming iterator whose length is unknown keeps online truncation.

Supervised answers train the correct word class on first exposure, including the answer boundary. The hidden state is computed before the target enters the vocabulary. Unlabelled text still predicts an unknown word and its spelling on first exposure. Typed QA is checked against the post-ingest graph before each batch trains. A contradictory or superseded typed label can be recorded as evidence while being excluded from decoder targets and replay. The training summary reports this as `blocked_qa`. A later conflict cannot erase previous gradients.

Replay samples earlier sources using indexed hash ranges. Distinct scopes have distinct replay keys. Newly stored typed examples carry assertion references so revalidation works even if the question cannot be parsed. Older examples without references use question parsing when possible. Rehearsal updates weights without repeating lexical observations. Validated lessons also earn replay credit. Semantic lookup separates scopes, while neural weights are shared across scopes.

An auxiliary answer loss contrasts different responses at their first differing token, including after shared prefixes. It samples up to eight unambiguous prompts of up to 64 tokens and considers the first 16 response positions. For a mixture of old and new prompts, up to three contrast updates fit within a short rehearsal budget. The main teacher-forced loss continues through longer answers. The auxiliary limits control training cost.

Validated feedback receives teacher-forced training. The decoder then checks every target, including the end boundary. It can adjust a weak target embedding and reduce interference with other positions. Each extra adjustment must improve both mean log likelihood and the worst token margin when rescored. The regular optimizer update still stands. See `r6_supervision` and `r6_metrics` for provenance, target counts and correction outcomes. A correction may still fail to produce the expected free-running answer.

Duplicate rule demonstrations retain provenance and do not repeat the composition update. Within a batch the strongest eligible observation supplies a repeated triple's confidence. Distinct labelled emotion excerpts remain separate language examples. A separate contrast step compares verified emotion labels only when distinguishable prompts and labels are present.

| Command | Interpretation |
| --- | --- |
| ask --strict | Verified evidence and symbolic proof. Ordinary ask also allows explicitly tentative observations. |
| ask --hybrid | The GRU may order supported alternatives and score proven chains. Confidence and evidence stay with the proof engine. Neural hints are advisory. |
| rank-path '["packs","shipped_to"]' '["sends_to","packs"]' | Unverified neural relation ranking. Use a leading ^ for inverse edges. |
| generate --question | Unverified autoregressive answer with the same GRU. Requires prior dialogue training. |
| deliberate | Bounded searches with varying proof depth and budgets. Repeated passes add no independent evidence. |
| evaluate and evaluate-language | Exact graph answers, abstention, or teacher-forced loss and OOV counts. |
| review and queue | Conflict and outstanding feedback inspection. |

## Goal-directed proofs and query plans

Ask for a subject and goal relation to use induced rules, or provide a path explicitly. The proof engine starts from known endpoints and uses the search budget for recursive depth when you omit `depth`. A depth setting can reduce that budget. An incomplete search may abstain. Graph proof search and lexical evidence are separate. Weight-aware generation accepts `--lexical-depth N` for longer lexical searches. The normal two-hop training lookup and per-hop shortlist stay small to keep training practical. Larger values cost additional time and memory.

The following command evaluates a read-only plan on the supplied demo.

```bash
python -B aria3.py --db demo/joint_example.db deliberate "$(cat examples/aria3_plan.json)" --json --scope demo
```

Each task can run a structured query. A value like `{"from_task":"package"}` reads a declared prerequisite's answer. Cycles, missing inputs, ambiguous intermediate answers and exhausted budgets block the result. With `tasks` and `dependencies` alone, the result is a topological ordering. The plan has no external side effects. Deliberation varies proof depth and work budget across six passes by default, then verifies the answer. These passes share the same evidence.

## Verification and profiling

```bash
python -B -m unittest discover -s tests -q
python -B -m benchmarks.learning_audit --seeds 3407 71 903 1819 --widths 32 64 --out audit.json
python -B -m benchmarks.answer_learning --out answers.json
python -B -m benchmarks.response_transfer --seeds 463 947 1873 2909 4069 5099 7001 9001 --out response_transfer.json
python -B -m benchmarks.answer_learning --seeds 1597 2584 4181 6765 10946 17711 28657 46368 --out extra_seeds.json
python -B -m benchmarks.alignment --out alignment.json
python -B -m benchmarks.proof_transfer --out proof.json
python -B -m benchmarks.context_probe --seeds 3407 71 903 1819 2579 8221 4073 9901 --out context.json
python -B -m benchmarks.throughput_probe --devices cpu --out throughput.json
python -B -m benchmarks.compare_training MANIFEST.json HELDOUT.txt --devices cuda:0 --engines stream window --rows 1024 --batch-rows 512 --replay-rate 0.10 --repeats 3 --profile compact --weighted --out engines.json
```

The benchmark uses independent fresh models and warm-up databases. Times include model loading, file hashing, training and checkpoint writes. For a separate short profile add `--trace-dir NEW_DIRECTORY` and use fewer rows. Profiling overhead affects timing. Compare held-out loss, target count, retries and tokens per second alongside rows per second. To run the included smoke comparison on CPU, substitute `examples/aria3_learning_manifest.json` and `examples/aria3_holdout.txt`, use `--devices cpu --profile tiny --rows 8 --batch-rows 8 --replay-rate 0` and use a fresh output filename.

The synthetic audit separates symbolic transfer, choice between two relation labels, generation under paraphrases, forgetting after a second stream and correction margins. It is a diagnostic for a small graph GRU. It cannot establish broad language-model parity. Earlier audit files refer to older builds.

## Testing directional composition

Run `python -B -m benchmarks.order_transfer --out order.json`. Four seeded experiments hold out both directions of unseen edge pairs. Each possible edge has balanced labels in both positions. Use the neural-only column to isolate the GRU's parametric scores. The graph-assisted column also uses previously supervised active programs in the same scope.

When two relations fill the same slots in at least two shared contexts with distinct outcomes and no inconsistent mappings, the composition scorer pools their embeddings. It retains an individual component for each relation. This feature helps propose neural completions. It cannot authorize a proof, rewrite a graph edge or merge identities. For `rank-path`, select the desired `--scope` or use `--neural-only` to bypass pooling at inference. Role matching checks all accepted, jointly supervised chains in the selected scope, including counterevidence. A training batch retains its current paths plus a rotating sample of up to 64 previous programs. Both program search and neural context have finite resource budgets.

The main research references are the [GPT-5 system card](https://openai.com/index/gpt-5-system-card/), [Anthropic's training description](https://www.anthropic.com/constitution), [Neural Logic Programming](https://arxiv.org/abs/1702.08367), [compositional path training](https://arxiv.org/abs/1506.01094), and [episodic rehearsal](https://arxiv.org/abs/1902.10486). ARIA uses supervised losses, contrastive ranking and verified feedback. These results do not establish a reproduction of any provider's reinforcement-learning pipeline.

## Stream speed calibration for the weighted 14-file run

The speed notebook uses the working DB named aria_3_joint_8878ce84.db from the previous notebook. Stop the previous process and wait for its verified export before switching. Keep the original input files and manifest. The speed notebook will not create an empty replacement for a missing checkpoint.

The following command compares the next 96 rows using private SQLite snapshots. Choose a new output filename. Keep enough space for a temporary training copy, journal and checkpoint. Do not run two trainers against the same database.

```bash
python -B -m benchmarks.tune_resume --db aria_3_joint_8878ce84.db --manifest aria3_training_manifest.json --out timing.json
```

The calibration matches the compact weighted stream workflow with batches of 512, a base window of 32, text and prompt multipliers of 2 and 8, and 10% replay. It warms up on disposable copies before timing training and checkpoint writes. It checks row offsets, target counts, update counts, replay counts, retries and loss against a native run. It keeps the baseline within 5% timing noise. A short trial cannot predict later high-vocabulary costs. The timed rows do not advance the original cursor.

The native implementation remains the CLI default. Setting ARIA_SCAN=packed packs first-layer parameters and activations for a CPU recurrent scan with custom gradients. Later layers, graph scoring and vocabulary projection stay on their assigned devices. This option supports float32 and float64 widths up to 128. It retains the GRU gates, causal attention, retained prefix, history cutoff, normalized cue and clipping policy. Small floating point differences can accumulate over many updates. Set ARIA_SCAN=native to revert at a checkpoint. The scan and device count can change without changing the stored training geometry. The runner does not suppress PyTorch stream warnings.
