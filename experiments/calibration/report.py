"""Check paired observations and regenerate the MNIST tables and figures offline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .design import LAMBDAS, REPETITIONS, SIZES
from .plots import draw, training_losses


def check_rows(data, full):
    """Require the complete study, including the weak-ridge attempts."""
    strong = {
        (rep, method, n, lam)
        for rep in REPETITIONS
        for method in ("fixed", "matched")
        for n in SIZES
        for lam in LAMBDAS
    }
    weak = {
        (rep, "fixed", SIZES[-1], lam) for rep in REPETITIONS for lam in (0.005, 1e-5)
    }
    expected = {(rep, SIZES[-1], lam) for rep in REPETITIONS for lam in LAMBDAS}
    for frame, keys, required in [
        (data, ["rep", "method", "n", "lam"], strong | weak),
        (full, ["rep", "n", "lam"], expected),
    ]:
        if (
            frame.duplicated(keys).any()
            or set(frame[keys].itertuples(index=False, name=None)) != required
        ):
            raise ValueError("incomplete, unexpected or duplicate study keys")
    if data.status.isna().any() or (data.status.ne("ok") & data.forecast.notna()).any():
        raise ValueError("invalid solver status")
    main = data[data.lam.isin(LAMBDAS)]
    if not (
        main.status.eq("ok").all()
        and np.isfinite(main[["risk", "forecast", "d"]]).all().all()
        and np.isfinite(full.full_cv).all()
    ):
        raise ValueError("the paired study requires complete primary results")
    extrapolated = main[main.n > SIZES[0]]
    if not np.allclose(
        extrapolated.kn, 512 / extrapolated.n * extrapolated.km, atol=1e-9, rtol=0
    ):
        raise ValueError("invalid Moreau scales")
    if not (
        (extrapolated.d >= 0) & (extrapolated.d <= extrapolated.alpha_m2 + 1e-9)
    ).all():
        raise ValueError("invalid variance gap")
    fixed = main[main.method == "fixed"]
    if (
        not np.isfinite(fixed.cv).all()
        or (fixed.groupby(["rep", "lam"]).cv.nunique() != 1).any()
    ):
        raise ValueError("invalid calibration CV benchmark")
    matched = main[main.method == "matched"]
    if not np.allclose(matched.bn**2, matched.b**2 + matched.d, atol=1e-9, rtol=0):
        raise ValueError("invalid target width")
    anchor = fixed[fixed.n == SIZES[0]]
    if not np.allclose(anchor.forecast, anchor.cv, atol=1e-8, rtol=0):
        raise ValueError("five-fold anchor does not match ordinary CV")


def stats(frame):
    error = frame.forecast - frame.risk
    return {
        "forecast": frame.forecast.mean(),
        "risk": frame.risk.mean(),
        "lo": frame.forecast.quantile(0.1),
        "hi": frame.forecast.quantile(0.9),
        "bias": error.mean(),
        "mae": error.abs().mean(),
    }


def summarize(data, full):
    check_rows(data, full)
    summary = []
    for (method, n, lam), group in data.groupby(["method", "n", "lam"]):
        ok = group[group.status == "ok"]
        row = {
            "method": method,
            "n": n,
            "lam": lam,
            "successes": len(ok),
            "failures": len(group) - len(ok),
        }
        row["measured_all"] = group.risk.mean()
        if len(ok):
            row.update(stats(ok))
        summary.append(row)
    comparisons = []

    def paired(n, label, a, b, benchmarks=False):
        delta = a[["forecast", "risk", "cv"]] - b[["forecast", "risk", "cv"]]
        row = dict(
            n=n,
            comparison=label,
            **stats(delta),
            splits=len(delta),
            correct=int((delta.forecast * delta.risk > 0).sum()),
        )
        if benchmarks:
            row.update(
                cv=delta.cv.mean(), cv_correct=int((delta.cv * delta.risk > 0).sum())
            )
            if n == SIZES[-1]:
                wide = full.pivot(index="rep", columns="lam", values="full_cv")
                gap = wide[0.10] - wide[0.05]
                row.update(
                    full_cv=gap.mean(),
                    full_cv_correct=int((gap * delta.risk > 0).sum()),
                )
        comparisons.append(row)

    for n, group in data.groupby("n"):
        indexed = group.set_index(["method", "lam", "rep"]).sort_index()
        for method in ("fixed", "matched"):
            paired(
                n,
                method + "_0.10_minus_0.05",
                indexed.loc[method, 0.1, :],
                indexed.loc[method, 0.05, :],
                method == "fixed",
            )
        for lam in LAMBDAS:
            paired(
                n,
                f"matched_minus_fixed_{lam:.2f}",
                indexed.loc["matched", lam, :],
                indexed.loc["fixed", lam, :],
            )
    return pd.DataFrame(summary), pd.DataFrame(comparisons)


def rebuild(source, out):
    data = pd.read_csv(source / "splits.csv")
    full = pd.read_csv(source / "full_cv.csv")
    summary, pairs = summarize(data, full)
    out.mkdir(exist_ok=True, parents=True)
    for name, frame in [("summary", summary), ("comparisons", pairs)]:
        frame.to_csv(out / f"{name}.csv", index=False, float_format="%.10g")
    a = summary[(summary.method == "fixed") & (summary.lam == 0.05)]
    b = pairs[pairs.comparison == "fixed_0.10_minus_0.05"]
    training_losses(summary, out)
    for start in [640, 512]:
        draw(start, a, b, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rebuild(args.source, args.output)
