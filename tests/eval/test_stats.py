from ragbench.eval.stats import bootstrap_ci, paired_bootstrap


def test_bootstrap_ci_contains_mean():
    vals = [0.0, 1.0] * 50
    mean, lo, hi = bootstrap_ci(vals)
    assert mean == 0.5
    assert lo < 0.5 < hi


def test_bootstrap_deterministic():
    vals = [i / 10 for i in range(30)]
    assert bootstrap_ci(vals, seed=3) == bootstrap_ci(vals, seed=3)


def test_bootstrap_drops_none_and_empty():
    assert bootstrap_ci([1.0, None, 1.0])[0] == 1.0
    assert bootstrap_ci([None, None]) == (None, None, None)


def test_paired_identical_zero_diff():
    a = [0.2, 0.5, 0.9, 0.1]
    r = paired_bootstrap(a, a)
    assert r["mean_diff"] == 0.0 and r["p_value"] == 1.0


def test_paired_clear_difference():
    r = paired_bootstrap([1.0] * 100, [0.0] * 100)
    assert r["lo"] > 0 and r["mean_diff"] == 1.0 and r["p_value"] < 0.01


def test_paired_drops_none_pairwise():
    r = paired_bootstrap([1.0, None, 0.0], [0.0, 1.0, 0.0])
    assert r["n"] == 2
