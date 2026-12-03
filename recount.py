"""Recompute trajectory-averaged terminal macro recalls from the public arrays."""
from pathlib import Path
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"


def recount(dataset):
    nbase, orders = {"DeepShip": (2, 12), "ESC50": (10, 5)}[dataset]
    table_baseline = {"DeepShip": "BADGE", "ESC50": "ProbCover-greedy"}[dataset]
    with np.load(RESULTS / (dataset + ".npz"), allow_pickle=False) as a:
        y, class_order = a["y"], a["class_order"]
        keys = set(zip(a["seed"].tolist(), a["order_id"].tolist()))
        expected = {(s, o) for s in (17, 42, 95) for o in range(orders)}
        if keys != expected or len(class_order) != len(expected):
            raise ValueError("missing or duplicated trajectories")
        sets = set(np.unique(y))
        if any(set(cs) != sets or len(cs) != len(sets) for cs in class_order):
            raise ValueError("class order mismatch")
        result = {}
        for key, name in [("piq", "PIQ"), ("expanded", "PIQ + expansion"),
                          ("kmeans", "K-means nearest-centroid"), ("table_baseline", table_baseline)]:
            preds = a[key]
            if preds.shape != (len(class_order), len(y)):
                raise ValueError("misaligned predictions")
            rr = np.array([[(p[y == c] == c).mean() for c in cs] for cs, p in zip(class_order, preds)])
            result[name] = 100 * np.array([rr.mean(), rr[:, :nbase].mean(), rr[:, nbase:].mean()])
        return result


if __name__ == "__main__":
    for dataset in ("DeepShip", "ESC50"):
        print(f"\n{dataset:<27}   Final     Old     New")
        for key, values in recount(dataset).items():
            print(f"{key:<27} " + " ".join(f"{v:7.2f}" for v in values))
