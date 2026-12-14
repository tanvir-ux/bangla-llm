from bangla_llm.data.dedup import (
    DedupConfig,
    exact_jaccard,
    exact_key,
    jaccard_estimate,
    minhash_signature,
    near_duplicate_indices,
)


def test_exact_key_ignores_repeated_whitespace():
    assert exact_key("বাংলা  দেশ") == exact_key("বাংলা দেশ")
    assert exact_key("বাংলা") != exact_key("দেশ")


def test_minhash_matches_near_copy_and_not_unrelated_text():
    base = "নদীর ধারে জেলেরা জাল শুকায় এবং সন্ধ্যায় ঘাটে চা বিক্রি হয়। " * 8
    near = base.replace("চা", "কফি", 1)
    other = "গ্রন্থাগারে নীরবতা লাগে। শিক্ষার্থীরা নোট লেখে এবং সন্ধ্যায় হলে ফেরে। " * 6
    config = DedupConfig(ngram=5, num_perm=64, threshold=0.8, seed=17)
    assert exact_jaccard(base, near, 5) > 0.85
    left = minhash_signature(base, config)
    right = minhash_signature(near, config)
    unrelated = minhash_signature(other, config)
    assert jaccard_estimate(left, right) >= 0.8
    assert jaccard_estimate(left, unrelated) < 0.5
    dropped = near_duplicate_indices([base, near, other], config)
    assert dropped == [1]


def test_lsh_path_finds_the_same_near_duplicate():
    base = "পদ্মা মেঘনা যমুনা এই তিন নদী দেশের কৃষি ও নৌপথকে বাঁচিয়ে রেখেছে। " * 10
    near = base.replace("তিন", "তিনটি", 1)
    config = DedupConfig(
        ngram=5,
        num_perm=64,
        threshold=0.8,
        seed=17,
        pairwise_limit=0,
        lsh_rows=4,
    )
    dropped = near_duplicate_indices([base, near], config)
    assert dropped == [1]
