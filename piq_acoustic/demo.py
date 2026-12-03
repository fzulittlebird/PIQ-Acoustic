"""A small CPU-only, synthetic example; classroom data, not paper metrics."""
import numpy as np
from piq_acoustic import expand_qnorm, select_kmeans, select_piq, select_random


def main():
    rng = np.random.default_rng(17)
    centers = rng.normal(size=(4, 16))
    trusted = np.repeat([0, 1], 5)
    labeled = centers[trusted] + rng.normal(size=(10, 16))
    hidden = rng.integers(4, size=48)  # available only to the simulated oracle
    pool = centers[hidden] + rng.normal(size=(48, 16))
    sources = np.repeat(np.arange(24), 2)
    picks = select_piq(pool, labeled, trusted, 5, sources=sources)
    print("PIQ:", picks, "Random:", select_random(pool, 5), "K-means:", select_kmeans(pool, 5))
    remaining = np.setdiff1d(np.arange(len(pool)), picks)
    # Buy labels only now, after the complete batch has been chosen.
    idx, pseudo, weights = expand_qnorm(pool[remaining], pool[picks], hidden[picks])
    print("Provisional clips:", len(idx), "effective pseudo-label mass:", round(weights.sum(), 3))


if __name__ == "__main__":
    main()
