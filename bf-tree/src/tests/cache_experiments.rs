use crate::{metric, BfTree, Config, LeafInsertResult, LeafReadResult};

/// Exercise normal eviction/merge/split under pressure before resetting the
/// cache. Verify updates/deletions survive, then verify full read promotion
/// never creates mini-pages. Both trials use the file backend.
#[test]
fn cache_experiment_reset_preserves_records_and_full_policy() {
    for record_cache in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let mut config = Config::new(temp.path().join("tree.db"), 64 * 1024);
        config
            .read_record_cache(record_cache)
            .read_promotion_rate(100);
        let mut tree = BfTree::with_config(config, None).unwrap();
        for id in 0u64..4000 {
            assert_eq!(
                tree.insert(&id.to_be_bytes(), &[1; 96]),
                LeafInsertResult::Success
            );
        }
        for id in (0u64..4000).step_by(3) {
            assert_eq!(
                tree.insert(&id.to_be_bytes(), &[2; 96]),
                LeafInsertResult::Success
            );
        }
        for id in (0u64..4000).step_by(5) {
            tree.delete(&id.to_be_bytes());
        }
        tree.clear_cache_for_experiment();
        assert_eq!(tree.get_buffer_metrics().ready_cnt, 0);
        // A second drain of an empty cache must be harmless.
        tree.clear_cache_for_experiment();
        metric::get_tls_recorder().reset();
        let mut out = [0; 96];
        for _ in 0..2 {
            for id in 0u64..4000 {
                let found = tree.read(&id.to_be_bytes(), &mut out);
                if id % 5 == 0 {
                    assert!(matches!(
                        found,
                        LeafReadResult::Deleted | LeafReadResult::NotFound
                    ));
                } else {
                    assert_eq!(found, LeafReadResult::Found(96));
                    assert_eq!(out, [if id % 3 == 0 { 2 } else { 1 }; 96]);
                }
            }
        }
        let metrics = serde_json::to_value(metric::get_tls_recorder().clone()).unwrap();
        if !record_cache {
            assert_eq!(metrics["counters"]["MiniPageRead"], 0);
            assert_eq!(metrics["counters"]["InsertCreatedMiniPage"], 0);
            assert!(metrics["counters"]["FullPageRead"].as_u64().unwrap() > 0);
        }
    }
}
