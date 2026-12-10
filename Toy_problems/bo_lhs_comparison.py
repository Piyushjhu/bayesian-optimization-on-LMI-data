"""Compare expected-improvement BO with a preplanned Latin hypercube."""

import argparse
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from ML_operations.src.latent_gp import LatentGP

from .sampling import latin_hypercube_1d

SEED_SHOTS = 4
METHODS = {"Bayesian optimization": "#7C3D91", "Latin hypercube": "#A45513"}
ROOT = Path(__file__).resolve().parents[1]


def objective(x):
    """The noiseless reference from the original one-dimensional tutorial."""
    x = np.asarray(x)
    return np.sin(3 * x) + 0.3 * np.cos(9 * x) + 0.5 * x


def run_comparison(shot_budget, repeats, noise_sd, seed):
    candidates = np.linspace(0, 2, max(401, 2 * shot_budget + 1))
    best_possible = objective(candidates).max()
    test_x = (np.arange(800) + 0.5) * 2 / 800
    test_y = objective(test_x)
    shots, metrics, example_fits = [], [], {}

    for trial, trial_seed in enumerate(np.random.SeedSequence(seed).spawn(repeats), 1):
        design_seed, noise_seed = trial_seed.spawn(2)
        schedule = latin_hypercube_1d(candidates, shot_budget, np.random.default_rng(design_seed))
        noise = np.random.default_rng(noise_seed).normal(0, noise_sd, size=shot_budget)
        for method in METHODS:
            xs = schedule[:SEED_SHOTS].tolist()
            ys = (objective(xs) + noise[:SEED_SHOTS]).tolist()
            for count in range(SEED_SHOTS, shot_budget + 1):
                features = np.array(xs)[:, None]
                gp = LatentGP().fit(features, ys, response_std=noise_sd)
                mean, sd = gp.predict(test_x[:, None])
                metrics.append({
                    "trial": trial, "method": method, "attempted_shots": count,
                    "peak_gap": best_possible - objective(xs).max(),
                    "curve_rmse": np.sqrt(np.mean((mean - test_y)**2)),
                })
                if count == shot_budget:
                    if trial == 1:
                        example_fits[method] = (mean, sd)
                    break
                if method == "Bayesian optimization":
                    available = candidates[~np.isin(candidates, xs)]
                    score = gp.expected_improvement(available[:, None], best_observed=max(ys))
                    next_x = available[np.argmax(score)]
                else:
                    next_x = schedule[count]
                xs.append(next_x)
                ys.append(float(objective(next_x) + noise[count]))
            shots.extend({
                "trial": trial, "method": method, "shot": i, "is_seed": i <= SEED_SHOTS,
                "x": x, "observed_y": y, "true_y": float(objective(x)),
            } for i, (x, y) in enumerate(zip(xs, ys), 1))
    return pd.DataFrame(shots), pd.DataFrame(metrics), test_x, example_fits


def plot_comparison(shots, metrics, test_x, fits, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.4), layout="constrained")
    repeats = metrics["trial"].nunique()
    fig.suptitle(f"Bayesian optimization and Latin hypercube · {repeats} paired toy runs", fontweight="bold")
    axes[0, 1].sharex(axes[0, 0])
    axes[0, 1].sharey(axes[0, 0])
    for ax, (method, color) in zip(axes[0], METHODS.items()):
        sample = shots.loc[shots["trial"].eq(1) & shots["method"].eq(method)]
        mean, sd = fits[method]
        ax.plot(test_x, objective(test_x), "--", color="#58616A", label="True function")
        ax.plot(test_x, mean, color=color, label="Final GP mean")
        ax.fill_between(test_x, mean - 1.96 * sd, mean + 1.96 * sd, color=color, alpha=0.15,
                        label="95% latent GP band")
        ax.scatter(sample["x"], sample["observed_y"], color=color, s=23, zorder=3, label="Observed shots")
        ax.set(title=f"{method} · First paired run", xlabel="Input x", ylabel="Response")
    axes[0, 0].legend(frameon=False, fontsize=8)

    for ax, (field, title, ylabel) in zip(axes[1], (
        ("peak_gap", "Finding the maximum", "Gap to the true peak"),
        ("curve_rmse", "Mapping the curve", "Prediction RMSE"),
    )):
        for method, color in METHODS.items():
            rows = metrics.loc[metrics["method"].eq(method)]
            quartiles = rows.groupby("attempted_shots")[field].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(quartiles.index, quartiles[0.5], "o-", ms=3, color=color, label=method)
            ax.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], color=color, alpha=0.15)
        ax.set(title=title, xlabel="Attempted shots", ylabel=ylabel, ylim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1, 0].legend(title="Median and middle 50%", frameon=False, fontsize=8, title_fontsize=8)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shot-budget", type=int, default=12, help="Total shots including the four common seeds")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--noise-sd", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "bo_lhs_tutorial")
    args = parser.parse_args()
    if (args.shot_budget <= SEED_SHOTS or args.repeats < 1 or args.seed < 0
            or not np.isfinite(args.noise_sd) or args.noise_sd < 0):
        parser.error("Use at least five total shots, a positive repeat count, and a finite nonnegative noise SD and seed.")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        shots, metrics, test_x, fits = run_comparison(args.shot_budget, args.repeats, args.noise_sd, args.seed)
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    shots.to_csv(output / "shots.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    plot_comparison(shots, metrics, test_x, fits, output / "comparison.png")
    settings = {key: value for key, value in vars(args).items() if key != "output_dir"}
    settings["seed_shots"] = SEED_SHOTS
    settings["gp_convergence_warnings"] = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
    (output / "run.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Results from {args.repeats} paired runs in {output}")


if __name__ == "__main__":
    main()
