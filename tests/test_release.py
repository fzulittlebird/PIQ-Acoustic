import numpy as np
import pytest
from piq_acoustic import expand_qnorm, select_kmeans, select_piq, select_random
from recount import recount


def setup_vectors():
    rng = np.random.default_rng(731)
    def vec(n):
        x = rng.normal(size=(n, 7)).astype("float32")
        return x / np.linalg.norm(x, axis=1, keepdims=True)
    return vec(24), vec(9), np.repeat([0, 1, 3], 3)


def test_archived_reference_sequence_on_synthetic_data():
    p, l, y = setup_vectors()
    got = select_piq(p, l, y, 9, sources=np.arange(24)//4)
    # Frozen from the research selector, not from this package's implementation.
    np.testing.assert_array_equal(got, [8, 18, 14, 21, 2, 4, 13, 19, 23])


def test_budget_and_missing_sources():
    p, l, y = setup_vectors()
    assert not len(select_piq(p, l, y, 0))
    np.testing.assert_array_equal(select_piq(p, l, y, 6),
                                  select_piq(p, l, y, 6, sources=np.arange(len(p))))
    assert len(set(select_piq(p, l, y, len(p), sources=np.zeros(len(p))))) == len(p)
    with pytest.raises(ValueError):
        select_piq(p, l, y, 25)
    with pytest.raises(ValueError):
        select_piq(np.zeros_like(p), l, y, 1)


def test_baselines():
    p, _, _ = setup_vectors()
    for method in (select_random, select_kmeans):
        picks = method(p, 7, seed=17)
        assert len(set(picks)) == 7 and min(picks) >= 0 and max(picks) < len(p)


def test_expansion_deduplicates_and_caps():
    p, l, y = setup_vectors()
    ids, labels, w = expand_qnorm(p, l, y, k=10)
    assert len(ids) == len(set(ids)) and len(ids) == len(w)
    for c in set(labels):
        assert w[labels == c].sum() <= (y == c).sum() + 1e-9


@pytest.mark.parametrize("dataset,expected", [
    ("DeepShip", [[57.42, 68.05, 46.79], [58.26, 66.32, 50.21]]),
    ("ESC50", [[76.18, 87.81, 73.27], [77.02, 87.64, 74.36]]),
])
def test_paper_endpoint_recount(dataset, expected):
    r = recount(dataset)
    np.testing.assert_array_equal(np.round([r["PIQ"], r["PIQ + expansion"]], 2), expected)
