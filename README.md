# PIQ-Acoustic

Prediction-Impact Querying for label-efficient acoustic class-incremental learning.
PIQ selects a small batch to annotate from a new pool of frozen embeddings.
It does not require the labels of the pool, a novelty detector, or the training
of an acoustic encoder inside the query loop.

**Paper:** *Beyond Novelty Scores: Prediction-Impact Querying for Acoustic
Class-Incremental Learning*. This repository provides the query algorithm,
optional neighborhood weighting, two simple controls, and a recount of the
terminal classification results. It is not an end-to-end audio training pipeline.

## Quick start

From the repository root using Python 3.9 or later:

```sh
python -m pip install -e '.[test]'
python -m piq_acoustic.demo
python recount.py
python -m pytest -q
```

For the query function alone, install with `python -m pip install -e .`.
The demo also calls the K-means control, which needs the `baselines` or `test`
extra. No GPU, audio download, or API key is needed.

```python
from piq_acoustic import select_piq

# pool: [N, D], labeled: [M, D], labels: [M] (trusted human labels).
# Use finite, nonzero floating-point embeddings in the same coordinate system.
picked = select_piq(pool, labeled, labels, budget=16, sources=recording_ids)
# picked contains row indices into pool. Request human labels only now.
```

## What PIQ does

Initialize unit prototypes by averaging the labeled vectors of each class.
Tentatively add each candidate as a prototype and score the **mean positive
per-sample decrease in predictive entropy** across the current unlabeled
pool (cosine softmax, temperature multiplier 8). Choose the highest-scoring
candidate, commit its prototype *virtually*, and rescore. A virtual prototype
does not mean that a new semantic class has been discovered. Only true labels
acquired after batch selection register classes. The reference arm uses the
new-prototype score only, positive clipping, and no nontrivial ball suppression.

If supplied, recording IDs are used only for equality: avoid another clip
from that source until eligible sources run out; then reopen unchosen clips.
If recording IDs are unavailable, omit `sources`; clips are treated as having
distinct sources. This is **not** identical to the published source-aware
protocol. Scoring is exhaustive: use window-sized pools, not a whole archive.

Controls: `select_random` samples without replacement; `select_kmeans`
queries the real clip closest to each of the budget-many K-means centroids
(Euclidean distance; five initializations). The latter is not K-medoids.

Optional `expand_qnorm` takes only the **remaining unqueried pool**, fresh
annotated anchors and their labels. It retrieves their nearest neighbors,
deduplicates them, and returns indices relative to that remaining pool,
pseudo-labels and weights. Use these only in the current classifier update.
QNorm caps total pseudo-label weight per class at the number of fresh human
labels of that class. It does not ensure correct pseudo-labels or bound changes
in predictions.

## Recount the reported results

`python recount.py` reads compact, ID-free arrays containing final predictions
and integer ground truth. It computes each class's recall, averages the relevant
classes within a trajectory, then averages trajectories with equal weight.
No audio or embeddings are in the arrays. The arrays permit **metric recount**,
not feature extraction or independent replication of the entire training run.

| Dataset / fixed partition | Incremental budget | Trajectories | K-means | PIQ | PIQ + expansion |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepShip development, recording-disjoint | 4 × 16 | 36 | 57.01 | 57.42 | 58.26 |
| ESC-50, audited fold 5 | 4 × 32 | 15 | 73.70 | 76.18 | 77.02 |

Numbers are **Final class-macro accuracy (%)**. The shared paper setting used
frozen BEATs features, PCA64 fitted on the initial training support, unit
normalization and a common ridge classifier. Budgets exclude initial labels.
Different trajectories reuse evaluation recordings; they are not independent
test corpora. The PIQ advantage over K-means is small on DeepShip; these
results do not establish universal superiority. See [metric corrections](ERRATA.md).

## Data and dependencies

- [DeepShip](https://github.com/irfankamboh/DeepShip) and
  [ESC-50](https://github.com/karolpiczak/ESC-50) are available from their
  respective maintainers under their own terms.
- [BEATs](https://github.com/microsoft/unilm/tree/master/beats) was used for
  the paper's frozen features; no pretrained weights are redistributed.
- The package uses NumPy and SciPy; the K-means baseline uses scikit-learn.
  No dataset or model rights are granted by this software repository.
