"""Recompute calibration forecasts and independent assessments for the MNIST study."""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from calibration import fit_target, forecast, logistic

from .design import LAMBDAS, REPETITIONS, SIZES, data, images, split


def calibration_only(x, y):
    blocks = []
    for lam in LAMBDAS:
        blocks.append(forecast(x, y, SIZES, lam))
        blocks.append(forecast(x, y, SIZES, lam, method="matched"))
    # Report weak-penalty attempts even when they fail.
    for lam in (0.005, 0.00001):
        blocks.append(forecast(x, y, [SIZES[-1]], lam))
    return pd.concat(blocks, ignore_index=True)


def ordinary_cv(x, y):
    losses = {}
    for lam in LAMBDAS:
        held = []
        for ids in np.array_split(np.arange(len(x)), 5):
            fitting = np.ones(len(x), dtype=bool)
            fitting[ids] = False
            w = fit_target(x[fitting], y[fitting], lam)
            held.extend(logistic(y[ids] * (x[ids] @ w)))
        losses[lam] = np.mean(held)
    return losses


def assess(predictions, train, test):
    x, y = data(train)
    v, labels = data(test)
    measured = []
    for row in predictions.itertuples():
        if row.method == "matched" and row.status != "ok":
            measured.append(np.nan)
            continue
        kwargs = {"width": row.bn, "k": row.kn} if row.method == "matched" else {}
        w = fit_target(x[: row.n], y[: row.n], row.lam, **kwargs)
        measured.append(logistic(labels * (v @ w)).mean())
    return measured


def one_split(rep):
    ca, tr, te = split(rep)
    x, y = data(ca)
    estimates = calibration_only(x, y)
    estimates.insert(0, "rep", rep)
    # The independent CV baseline always trains the unmodified logistic loss.
    cv = ordinary_cv(x, y)
    estimates["cv"] = estimates.lam.map(cv).where(estimates.method == "fixed")
    estimates["risk"] = assess(estimates, tr, te)
    print(f"Completed split {rep}", flush=True)
    return estimates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/splits.csv"))
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--one", action="store_true", help="Smoke test on split 1 only")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output file")
    images("train")
    with Pool(args.jobs) as pool:
        batches = pool.map(one_split, [1] if args.one else REPETITIONS)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    pd.concat(batches, ignore_index=True).to_csv(
        args.output, index=False, mode="x", float_format="%.12g"
    )
