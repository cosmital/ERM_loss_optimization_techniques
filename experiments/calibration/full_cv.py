"""Ordinary five-fold CV on all target training images. No calibration inputs."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from calibration.fit import fit_target
from calibration.losses import logistic

from .design import LAMBDAS, REPETITIONS, data, images, split


def evaluate(rep):
    _, train, _ = split(rep)
    x, y = data(train)
    total = np.zeros(len(LAMBDAS))
    for validation in np.array_split(np.arange(len(train)), 5):
        fitting = np.ones(len(train), dtype=bool)
        fitting[validation] = False
        w = None
        for i, lam in enumerate(LAMBDAS):
            w = fit_target(x[fitting], y[fitting], lam, start=w)
            total[i] += logistic(y[validation] * (x[validation] @ w)).sum()
    return [
        {"rep": rep, "n": len(train), "lam": l, "full_cv": t / len(train)}
        for l, t in zip(LAMBDAS, total)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/full_cv.csv"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    images("train")
    with Pool(args.jobs) as pool:
        rows = pool.map(evaluate, REPETITIONS)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame([r for batch in rows for r in batch]).to_csv(
        args.output, index=False, mode="x"
    )
