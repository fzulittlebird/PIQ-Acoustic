"""Prediction-Impact Querying for pools of frozen feature vectors."""
import numpy as np
from scipy.special import softmax

__all__ = ["select_piq", "select_random", "select_kmeans", "expand_qnorm"]


def _vectors(x):
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] < 1 or not np.issubdtype(x.dtype, np.floating):
        raise ValueError("expected a matrix of floating-point embeddings")
    if x.dtype not in (np.float32, np.float64):
        x = x.astype(np.float32)
    if not np.isfinite(x).all():
        raise ValueError("embeddings must be finite")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("zero embeddings have no cosine direction")
    # Do not introduce a second normalization round on the paper's unit inputs.
    return x if np.allclose(norms, 1., atol=1e-6, rtol=0) else x / norms


def _budget(q, n):
    if isinstance(q, (bool, np.bool_)) or not isinstance(q, (int, np.integer)) or not 0 <= q <= n:
        raise ValueError("budget must be an integer between zero and the pool size")


def _entropy(mu, pool):
    p = softmax((pool @ mu.T) * 8., axis=1)
    return -(p * np.log(p + 1e-8)).sum(axis=1)


def select_piq(pool, labeled, labels, budget, *, sources=None):
    """Return pool-relative indices, in selection order; no pool labels are required.

    The inputs are frozen embeddings in the same coordinate system. Optional
    source IDs denote recordings, not classes. A selected source is blocked
    within this batch until all remaining sources have been exhausted.
    """
    z, known = _vectors(pool), _vectors(labeled)
    y = np.asarray(labels)
    if z.shape[1] != known.shape[1] or y.shape != (len(known),) or not len(known):
        raise ValueError("provide matching embeddings and one trusted label per labeled row")
    _budget(budget, len(z))
    src = np.arange(len(z)) if sources is None else np.asarray(sources)
    if src.shape != (len(z),) or not np.all(src == src):
        raise ValueError("provide one non-missing source ID per pool row")
    supports = [known[y == c] for c in np.unique(y)]
    mu = np.stack([v.mean(0) for v in supports])
    mu = mu / np.maximum(np.linalg.norm(mu, axis=1, keepdims=True), 1e-12)
    totals = [v.sum(0) for v in supports]
    counts = [len(v) for v in supports]
    active = np.ones(len(z), dtype=bool)
    chosen, virtual = [], []
    while len(chosen) < budget:
        if not active.any():
            active[:] = True
            active[chosen] = False
        ids = np.flatnonzero(active)
        before = _entropy(mu, z)
        scores = np.full(len(ids), -np.inf)
        for j, i in enumerate(ids):
            x = z[i:i+1]
            # Retain the exact-direction exclusion from the reference run.
            if any((x @ v[None].T)[0, 0] >= 1.0 for v in virtual):
                continue
            after = _entropy(np.vstack([mu, x / np.linalg.norm(x)]), z)
            scores[j] = np.maximum(before - after, 0.).mean()
        best = int(scores.argmax())
        i = int(ids[best])
        chosen.append(i)
        x = z[i:i+1]
        if np.isfinite(scores[best]):
            v = x / np.linalg.norm(x)
            mu = np.vstack([mu, v]); virtual.append(v[0].copy())
            totals.append(x[0].copy()); counts.append(1)
        else:
            # Reference tie fallback when every eligible direction is a duplicate.
            j = int((x @ mu.T).argmax())
            totals[j] = totals[j] + x[0]; counts[j] += 1
            v = totals[j] / counts[j]
            mu[j] = v / max(np.linalg.norm(v), 1e-12)
        active[i] = False
        active &= src != src[i]
    return np.asarray(chosen, dtype=int)


def select_random(pool, budget, *, seed=0):
    """Plain random sampling without replacement."""
    _budget(budget, len(pool))
    return np.random.default_rng(seed).choice(len(pool), budget, replace=False)


def select_kmeans(pool, budget, *, seed=0):
    """One real clip nearest each K-means centroid, not K-medoids."""
    from sklearn.cluster import KMeans
    z = _vectors(pool); _budget(budget, len(z))
    if not budget:
        return np.empty(0, dtype=int)
    km = KMeans(n_clusters=budget, n_init=5, random_state=seed).fit(z)
    chosen = []
    for j, center in enumerate(km.cluster_centers_):
        ix = np.flatnonzero(km.labels_ == j)
        if len(ix):
            chosen.append(int(ix[np.linalg.norm(z[ix] - center, axis=1).argmin()]))
    if len(chosen) < budget:
        chosen.extend(i for i in np.random.default_rng(seed).permutation(len(z)) if i not in chosen)
    return np.array(chosen[:budget], dtype=int)


def expand_qnorm(unqueried, anchors, labels, *, k=5):
    """Return unique unqueried indices, pseudo-labels and class-capped weights.

    Apply them to the current update only. Keep only the trusted anchors in
    persistent memory. The mass cap is not a guarantee about prediction error.
    """
    if not isinstance(k, (int, np.integer)) or isinstance(k, (bool, np.bool_)) or k < 1:
        raise ValueError("k must be a positive integer")
    u, a = _vectors(unqueried).astype(np.float64), _vectors(anchors).astype(np.float64)
    labels = np.asarray(labels)
    if u.shape[1] != a.shape[1] or labels.shape != (len(a),):
        raise ValueError("anchors, labels and unqueried embeddings must align")
    if not len(u) or not len(a):
        return np.empty(0, int), labels[:0], np.empty(0, float)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    dist = 1. - a @ u.T
    ids = np.unique(np.argsort(dist, axis=1, kind="stable")[:, :k])
    pseudo = labels[dist[:, ids].argmin(axis=0)]
    weights = np.empty(len(ids))
    for c in np.unique(pseudo):
        mask = pseudo == c
        weights[mask] = min(1., np.count_nonzero(labels == c) / mask.sum())
    return ids, pseudo, weights
