use plato_tile_dedup::SimilarityDetector;
#[test]
fn critical_refusal_beats_similarity() {
    let d = SimilarityDetector::new();
    for (a, b) in [
        ("Is the lock on?", "Is the lock off?"),
        ("What is 2 plus 2?", "What is 2 plus 3?"),
        ("How do I enable it?", "How do I not enable it?"),
    ] {
        let r = d.detect(a, b);
        assert!(!r.should_merge, "{a} vs {b}: {r:?}");
    }
}
#[test]
fn exact_and_structure_floor() {
    let d = SimilarityDetector::new();
    assert!(d.detect("", "").should_merge); // exact fast path
    let r = d.detect("What is alpha?", "Why is beta?");
    assert_eq!(r.structure, 0.5); // never 0
    assert!(r.weighted >= 0.05);
}
