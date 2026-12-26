# plato-tile-dedup

Flags tile questions that look like duplicates.

## Install

```sh
cargo add plato-tile-dedup
```

## Usage

```rust
use plato_tile_dedup::SimilarityDetector;

let detector = SimilarityDetector::new();
assert!(detector.detect("What is Rust?", "what is rust?").should_merge);

let r = detector.detect("Is the lock on?", "Is the lock off?");
assert!(!r.should_merge);
```

The score blends exact match, shared keywords, hashed character trigrams and question type. It compares spelling, not meaning. A merge is refused when negations, direction or time words, question words or numbers differ, but it does not know antonyms such as "enable" and "disable". Treat `should_merge` as a suggestion to review.

## Version history

- 2.1.0 (see crates.io): questions that differ in negation, direction, time or number are no longer flagged.
- 2.0.0: four-stage detector.

## License

MIT
