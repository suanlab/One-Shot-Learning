import rlab as rl


def test_data_and_model():
    X, y = rl.data.make(400, seed=0); m = rl.models.train(X[:300], y[:300], steps=100)
    assert X.shape == (400, 25) and 0.5 < rl.models.accuracy(m, X[300:], y[300:]) <= 1


def test_stats():
    m, lo, hi = rl.stats.mean_ci([0.8, 0.82, 0.79, 0.81]); assert lo <= m <= hi
    assert rl.stats.paired_permutation([1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]) < 0.05
    assert rl.stats.bonferroni([0.01, 0.04]) == [True, False]
    lo, hi = rl.stats.binom_ci(80, 100); assert lo < 0.8 < hi


def test_leak_direction():
    X, y = rl.data.random_labels(100, 500, seed=1)
    assert rl.leak.cv_accuracy(X, y, leak=True) > rl.leak.cv_accuracy(X, y, leak=False)


def test_tracker(tmp_path):
    p = tmp_path / "log.jsonl"; rl.tracker.log(p, {"a": 1}, {"acc": 0.9}); rl.tracker.log(p, {"a": 1}, {"acc": 0.91})
    recs = rl.tracker.load(p); assert len(recs) == 2 and recs[0]["hash"] == recs[1]["hash"]


def test_multiple_tests_sim():
    raw, bonf, p = rl.stats.multiple_tests_sim(reps=200)
    assert raw > bonf and len(p) == 20
