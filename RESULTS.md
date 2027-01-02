# ARIA 3.0 | Joint learning verification

**2 January 2027 · Ready for a controlled Kaggle run.** The release includes one graph-connected GRU, a fresh demonstration database, a Kaggle notebook, tests and raw benchmark results. The CPU tests exercise learning and inference through the shipped trainer. The full R7 checkpoint and Kaggle accelerators were unavailable for this check.

## What changed after the previous ZIP

| Failure or weakness | Change and verification |
| --- | --- |
| New answer words could first train the unknown class | The first supervised target now trains its own output row. A test captures the actual class indices on reference, window and stream engines. Ordinary unseen prose retains its unknown-word and spelling treatment. |
| Two contradictory labels trained opposite answers | The post-batch graph now filters typed labels before decoder training and replay. Both assertions remain auditable. The test pair yields zero decoder targets and zero new replay records. |
| Replay could merge identical examples across scopes | Replay keys include the scope. New typed labels store assertion IDs, allowing revalidation after a fact changes even if a question is opaque. Existing records lacking IDs use parsing when possible. |
| A correction could miss a later word or end too soon | Every token including the end boundary contributes to the score. Extra adjustments require higher mean log probability and a better worst margin. Competing positions can be separated using their hidden-state difference. |
| Repeated demonstrations could overweight the same rule | Only distinct demonstrations trigger additional composition supervision. Matching considers all active jointly supervised chains. A regression test verifies that conflicting rule 66 prevents unsafe role pooling. Only the auxiliary training sample rotates through up to 64 additional programs. |
| Inverse lookup could silently miss verified subjects | Candidate selection filters verified records before applying a budget. Proof and branch capacities follow the requested budget. Tests recover both verified subjects among 142 observed distractors. Incomplete searches can abstain. |
| Emotion labels and lesson-only batches | Zero intensity produces no positive signal. Different utterances remain distinct. Training compares verified labels for unambiguous examples and grants replay credit to validated lessons. |
| Resuming with different attention settings | The runner now checks the decoder and rejects incompatible requested head counts before training. Existing geometry stays intact. |

The decoder, optimizer state, evidence, replay and byte offsets share one SQLite database. A successful resume applies the updated learner to subsequent batches. Previously completed streams are skipped. A later correction can change future answers and block stale replay, but earlier gradients can still influence the shared parameters. Semantic scopes do not isolate neural weights.

## Measured learning

All tasks here use small generated datasets. Exact answer counts include the full generated answer. Additional seeds vary initialization while keeping the task templates fixed.

| Probe | Result | What was tested |
| --- | --- | --- |
| Instruction variants | Previous ZIP **16/32**, current **31/32**, extra seeds **29/32** | Four labels, eight exposures each. The held-out wording adds “please”. The current model scored just 2/32 on these variants after one exposure. |
| Later-word correction | Previous ZIP **0/8**, current **8/8**, extra seeds **8/8** | The wrong answer “New Vale” was taught four times. A verified fact and independent feedback supported “New Port”. Graph answering was disabled during scoring. |
| Other correction shapes | **32/32** across eight seeds, including 16/16 on four seeds added after tuning | Shorter, longer, first-word and third-word changes on fresh checkpoints. |
| Emotion classification | **54/64** held-out phrases across eight seeds | Eight training phrases and eight held-out combinations of familiar cues and sentence frames per seed. Two labels, joy and fear. This measures labelled classification only. |
| Fact alignment | **5/32 → 11/32 → 29/32 → 32/32** | Zero, one, four and eight updates on known item–value associations, four seeds, no language targets. This tests fitting. |
| Ordered relation transfer | **65/72** neural only, **72/72** with graph role pooling | Two possible relation labels. Both directions of each held-out pair were withheld. Pooling was toggled at inference on the same trained models. |
| Goal-directed proof | **12/12** complete, **24/24** correctly withheld | Three complete chains and six broken or contradicted chains, each tested at 8, 16, 32 and 64 steps. The model learned 63 rules from 126 demonstrations. The query supplied a subject and goal, without a path. |
| Supplied paths and unfamiliar subjects | **72/72** per seed | The same 72 graph cases repeat across four seeds, including missing and beyond-end links. |
| Delayed answer cue | **64/64** four heads, **32/64** one head | Eight seeds. Two answers, repeated filler and held-out gaps of 21, 23, 25 and 27 tokens. Both one-head prompt window settings scored 32/64. |

The supplied planning example resolves a two-task dependency, checks the evidence and returns Valley. Six passes vary search budgets and depth on the same evidence. The planner executes read-only graph queries. These passes do not supply six independent factual sources.

## Continual learning

Each run taught four associations eight times and then four different associations eight times. These totals aggregate four seeds. The final column measures teacher-forced loss on old prompts with “please” added. Lower loss is better.

| GRU width | Replay in second stream | Old before | Old after | New after | Old variant loss |
| --- | --- | --- | --- | --- | --- |
| 32 | 0% | 15/16 | 0/16 | 13/16 | 1.897 |
| 32 | 10% | 15/16 | 3/16 | 12/16 | 1.237 |
| 32 | 25% | 15/16 | 10/16 | 14/16 | 0.486 |
| 64 | 0% | 16/16 | 3/16 | 15/16 | 2.353 |
| 64 | 10% | 16/16 | 10/16 | 16/16 | 1.324 |
| 64 | 25% | 16/16 | 14/16 | 15/16 | 0.167 |

At width 64 and 25% replay, the previous ZIP retained 11/16 and acquired 16/16. The current model retained 14/16 and acquired 15/16. At 10% it retained 10/16 and acquired 16/16. Extra contrast steps cost compute. The existing R7 setting remains 10%. Changing an in-progress stream's policy is rejected.

## Timing and checkpoint integrity

- **Matched CPU timing** used six alternating pairs against the previous ZIP in the same process. Median throughput was **45.14 rows/s before and 44.57 now**. Both runs used 96 short repetitive sentences, one warm-up database per trial, width 64, three GRU blocks, one history head, weighted stream training, a 32-token base window and 10% replay. Every trial produced 1,249 targets, 96 updates and held-out loss 0.291659. Trial variation exceeded the 1.3% difference. There is no demonstrated speedup.
- **Mixed eight-row smoke test** measured 24.85 rows/s for stream and 25.91 for window over three CPU repetitions. Both trained 22 decoder targets and reached held-out loss 3.75759. Twelve of nineteen held-out tokens were unknown. This workload is too small to choose a GPU engine or estimate production speed.
- **Fresh demo** trained five rows, resumed for three and resumed again for zero. The verified snapshot passed SQLite integrity and foreign-key checks. It inferred Valley for a new sender and abstained for a stranger.
- **Compatibility check** created a separate one-head checkpoint with the previous ZIP. The new runner resumed its verified copy for two rows, paired the dialogue, kept weighted retrieval, then processed zero rows. The original file digest stayed unchanged. The demo is separate from any existing training database.
- **Notebook** defaults to smoke mode, which leaves the working database alone. The optional real-data comparison uses fresh models with up to 1,024 training rows, 512-row batches, 10% replay and a separate held-out file. It reports actual history heads, retries, target throughput, replay and peak CUDA allocations. A small fresh run cannot predict the cost of a large resumed vocabulary.

## Reproduction

The CPU suite ran **227 tests under PyTorch 2.16.0+cpu**. It passed 222, skipped five CUDA-only tests and had zero failures. These results do not include a Kaggle GPU run.

Use the commands in README_ARIA3.md. The results folder contains the raw measurements. Files beginning with prior refer to the previous ZIP. The R7 lookup timing is an earlier isolated measurement on a different computer. It measures lexical retrieval only. For new measurements, choose unused output names.

## Comparison with published training methods

[OpenAI's GPT-5 system card](https://openai.com/index/gpt-5-system-card/) describes a system combining different kinds of models and routing. [Anthropic's training overview](https://www.anthropic.com/constitution) describes pretraining, supervised examples and reinforcement learning. ARIA uses next-token and spelling prediction, direct answer supervision, contrastive losses, verified corrections and explicit graph proofs. This release has no equivalent large-scale reinforcement-learning run or matched frontier-model evaluation.

[Neural rule learning](https://arxiv.org/abs/1702.08367), [compositional graph training](https://arxiv.org/abs/1506.01094) and [episodic rehearsal](https://arxiv.org/abs/1902.10486) informed the experiments. The findings above are ARIA measurements. The small generated tasks do not establish broad reasoning, unrestricted context, human-level understanding or parity with any commercial model.
