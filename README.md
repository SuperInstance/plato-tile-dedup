# plato-tile-dedup

Flags tile questions that look like duplicates, by blending exact match,
keyword Jaccard, hashed character-trigram cosine, and question type —
with a hard refusal when negations, direction/time words, question
words, or numbers differ. It compares spelling, not meaning.

```toml
[dependencies]
plato-tile-dedup = "2.1.1"
```

## Why it exists

Should these two questions be merged into one tile? A wrong merge is
worse than a missed duplicate, so the detector is built to refuse:
surface similarity proposes, critical-word comparison vetoes. It is not
semantic search (no embeddings — the "embedding" stage is hashed
trigrams, renamed honestly in the theory below), does not know antonyms
such as "enable"/"disable", and `should_merge` is a suggestion to
review, never an instruction. For the tile lifecycle that consumes the
verdict use
[plato-tile-core](https://github.com/SuperInstance/plato-tile-core),
whose built-in `Dedup` stage is a simpler Jaccard check.

## Theory

`detect(q1, q2)` computes four stage scores in `[0, 1]`:

1. Exact: 1 iff the strings agree after lowercasing and whitespace
   normalisation. Exact match short-circuits: all stages report 1.0
   (uncomputed) and `should_merge` is true — including two empty
   strings.
2. Keyword: Jaccard `|A ∩ B| / |A ∪ B|` over non-stopword tokens of
   length ≥ 2 (numbers exempt from the length rule). If either side has
   no keywords the score is 0, even if both are empty.
3. Trigram: cosine similarity of 32-bucket hashed character-trigram
   count vectors (byte windows, lowercased). Hash collisions are
   inherent at 32 buckets; strings under 3 bytes score 0. This is a
   spelling fingerprint, not a semantic embedding.
4. Structure: 1 if both questions classify to the same type
   (`WhatIs`, `HowTo`, `Why`, … by prefix), else 0.5 — never 0, so the
   default weighted score has a floor of 0.05.

`weighted = 0.1·exact + 0.3·keyword + 0.5·trigram + 0.1·structure` by
default. Weights are not normalised: custom weights can push
`weighted` outside `[0, 1]`. Merge rule: if the critical parts differ
— each critical word (negation, direction, time, question word) paired
with the following word, plus every number and explicit minus sign —
refuse with reason `critical_words_differ`, whatever the score.
Otherwise merge iff `weighted >= threshold` (default 0.85; a NaN
threshold never merges except via the exact fast path). Costs are
linear in input length; `find_candidates` is O(candidates) detections,
sorted by descending `weighted`, mergeable only.

## Worked example

"Is the lock on?" vs "Is the lock off?" share almost every character,
but `on`/`off` are critical words, so the merge is refused. Identical
questions up to case merge exactly.

```rust
use plato_tile_dedup::SimilarityDetector;

let d = SimilarityDetector::new();
assert!(d.detect("What is Rust?", "what is rust?").should_merge);
let r = d.detect("Is the lock on?", "Is the lock off?");
assert!(!r.should_merge);
assert_eq!(r.reason, "critical_words_differ");
let r = d.detect("How do I sort a list?", "How do I sort a list in Rust?");
assert!(r.weighted > 0.0 && r.weighted <= 1.0);
```

## API guide

`SimilarityDetector::new()` (threshold 0.85, default weights),
`with_threshold(t)`, `with_weights(SimilarityWeights)`;
`detect(q1, q2) -> SimilarityResult` with per-stage fields `exact`,
`keyword`, `embedding` (the trigram score — field name kept for
compatibility), `structure`, `weighted`, `should_merge`, `reason`;
`find_candidates(query, &[&str]) -> Vec<(usize, SimilarityResult)>`.
No `Result`, no panics on empty or non-ASCII input (tokenisation is
Unicode-alphanumeric; trigrams are bytes).

## Honest limitations

- Spelling, not meaning: paraphrases with disjoint vocabulary score
  low; antonyms outside the critical list ("enable"/"disable") are
  invisible.
- 32 trigram buckets collide heavily; the score is a coarse filter.
- Question-type classification is English prefix matching.
- Custom weights/threshold are unvalidated (see Theory).

## Not this? Look next

- Need the full tile pipeline (validate/score/store)? Use
  [plato-tile-core](https://github.com/SuperInstance/plato-tile-core).
- Need caching of search results? Use
  [plato-tile-cache](https://github.com/SuperInstance/plato-tile-cache).
- Need semantic similarity? Use an embedding model; this crate will
  refuse some true duplicates and that is by design.

## Goes with

Recipe: new question → `find_candidates` against stored questions →
human or policy reviews `should_merge` → merge into the surviving tile
in plato-tile-core's `Store`. Companions:
[plato-tile-core](https://github.com/SuperInstance/plato-tile-core)
(storage/versions) and
[plato-tile-cache](https://github.com/SuperInstance/plato-tile-cache)
(result caching). Handoff types: `&str` questions in,
`SimilarityResult` out.

## Help improve / expand

- Widen the trigram vector behind a constructor option; invariant:
  default scores unchanged on existing tests.
- Add antonym pairs to the critical list with a test per pair.
- A pair differing only in negation, direction, or number that merges
  falsifies the refusal claim — submit it.

## References

- Jaccard, P. (1912). The distribution of the flora in the alpine zone.
  *New Phytologist* 11(2), 37–50.
- Broder, A. Z. (1997). On the resemblance and containment of
  documents. *Proc. Compression and Complexity of Sequences*. (Shingle
  fingerprints, the trigram stage's ancestor.)

MIT. Zero dependencies.
