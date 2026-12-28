# ARIA 3.0 adaptive evidence update

Use the existing ARIA 3.0 checkpoint and original ordered manifest. Keep training geometry, devices as supported, engine, window, batch size and replay configuration compatible. Restart the Python process to load the updated package. Do not run fresh initialization. The checkpoint schema, neural optimizer, vocabulary, graph IDs, streams and cursor policy are unchanged.

## How to use it

Natural-language Engine.ask and grounded Query.answer can return stop=tentative and verification=observed. Clients must display this distinction. Use allow_observed=False or aria3.py --db PATH ask "QUESTION" --strict for verified-only graph answers. The Engine dictionary API stays strict by default. Pass allow_observed=True for a plain forward subject and relation lookup. No tentative claims are used as proof premises. Original observed rows retain their provenance. No automatic rewrite of verified status occurs.

## What learns

- Distinct source votes, agreement on other subjects, and evidence reviews change source and claim scores on read. Repeating a row in the same source is not another vote. Agreement can reflect shared errors. Scores are estimates, not calibrated truth probabilities.
- Text ingestion no longer prefilters sentences by a short list of English keywords or rejects whole records above 8192 characters. It still uses the existing sentence extractor. For new relation wording, two distinct subjects with verified positive entity facts and aligned excerpts can teach a subject-phrase-object template. A conflicting phrase is ignored. This is narrow supervised induction, not arbitrary unsupervised language learning.
- Old text that never produced assertions is not recoverable from the cursor. To re-extract it later, use the original source files and a separate deduplicated semantic pass. Do not reset cursors or replay the entire neural schedule.

## Training and inference limits in this build

Use the existing ARIA 3.0 DB and the same ordered manifest. Restart Python with this code and keep the current stream's original settings. Do not initialize a new DB. Parameters such as the 32-token window, 512-row commits, 0.10 replay ratio and stored context lengths are not automatically increased. New schedules can choose larger settings. R6 checkpoints remain readable without a conversion. A stream trained with this build can acquire more replay entries and different semantic observations than an old run. Keep a backup before switching.

### What changed

- No preset maximum window, batch row count, record bytes, thread count, fresh model width or block count, learning rate, history length or anchor count. Positive values, architectural minimums and device compatibility still apply. Memory and time use can grow sharply. The 8 MiB batch target splits batches between records without dropping oversized records.
- Replay stores all distinct eligible payloads by default, including records over 4 KiB. Storage grows over time. The ratio is a nonnegative count of past records per new eligible example. Replay samples without replacement from available records. No per-batch ceiling of 64. Repetition in one source does not establish independent evidence. Old evicted samples cannot be reconstructed. Replay counts are temporary per connection and updated transactionally.
- Longer sentences reach the extractor. Large QA prompts use stored templates. Unparsed QA feedback no longer stops at 256 examples. Feature weights accumulate past +/-8, and contrast updates process all distinct features. Low-trust sentences and directly parsed or explicitly labelled QA can create observations. Inferred untrusted QA masks go to review.
- Verified facts with positive support no longer face an absolute 0.45 floor. Competing functional values require both stronger aggregate evidence and more independent supporting sources to select one. Positive and negative evidence about the same value can cause abstention even when one is weak. A small positive verified score can now produce an answer. Read the confidence and verification fields. Scores are not calibrated probabilities.
- Explicit graph paths can exceed six steps. Long teaching chains can induce a path rule without enumerating every permutation. Large premise sets use a single shortest connecting path, not an exhaustive search. Branching or disconnected examples may fail to induce the intended rule. Inference budgets and conflict checks still apply.

### Remaining behavior

Training learns from the records it receives. It cannot recover text absent from the checkpoint. Semantic extraction still depends on grammar, learned patterns, distinct examples and enough context. The source-trust threshold of 0.8 still controls verified labels and privileged operations such as installing rules, aliases or reviews. A tentative one-hop observation is not used as a verified proof. Query routing retains ambiguity checks, reasoning search limits and finite arithmetic bounds. The existing GRU, tokenizer and inference algorithms have not been replaced. Health checks, data identity, validation split isolation, transaction rollback and source provenance are preserved. Older audit files describe earlier experiments.
