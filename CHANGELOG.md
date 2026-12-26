# Changelog

## 2.1.0

Release date: see crates.io.

### Fixed
- Questions differing in a negation, direction or time word, question word or number are not merged ("before" and "after" were).
- Two-letter words and digits count as keywords.

### Changed
- Reason `high_semantic_similarity` is now `high_trigram_similarity`.
