"""Compare Bayesian optimization, active learning, and Latin hypercube on the HELIX twin."""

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

from . import lmi_digital_twin as twin
from .lmi_active_learning import SEED_SHOTS
from .lmi_stress_control import calibrated_stress_range, plan_stress_shot
from .lmi_stress_learning import ROOT, record_stress_shot, run_stress_learning
from .sampling import latin_hypercube_1d as latin_hypercube_stresses

METHOD_COLORS = {
    "Bayesian optimization": "#7C3D91", "Latin hypercube": "#A45513", "Active learning": "#215D9C",
}
REFERENCE_COLOR = "#58616A"

def evaluate_spall(shots, reference):
    """Refit the same achieved-stress GP at each budget and score against the twin."""
    truth = reference[twin.SPALL].to_numpy(dtype=float)
    defined = np.isfinite(truth)
    test_stress = reference.loc[defined, twin.STRESS].to_numpy()[:, None]
    rows = []
    for count in range(SEED_SHOTS, len(shots) + 1):
        prefix = shots.iloc[:count]
        usable = prefix.loc[prefix["Usable_Spall_Label"]]
        mean = sd = np.full(defined.sum(), np.nan)
        rmse = coverage = np.nan
        if len(usable) >= 2:
            gp = LatentGP().fit(usable[[twin.STRESS]].to_numpy(), usable[twin.SPALL], usable[twin.SPALL_SD])
            mean, sd = gp.predict(test_stress)
            error = np.abs(mean - truth[defined])
            rmse = np.sqrt(np.mean(error**2))
            coverage = 100 * np.mean(error <= 1.96 * sd)
        rows.append({
            "attempted_shots": count,
            "usable_spall_shots": len(usable),
            "nominal_rmse_gpa": rmse,
            "reference_in_gp_band_percent": coverage,
            "best_observed_spall_gpa": usable[twin.SPALL].max(),
        })
    fit = pd.DataFrame({twin.STRESS: test_stress[:, 0], "mean": mean, "sd": sd})
    return pd.DataFrame(rows), fit


def run_comparison(grid, reference, *, query_budget, repeats, seed):
    """Compare the full designs with paired launch and diagnostic draws."""
    total_shots = SEED_SHOTS + query_budget
    all_shots, all_metrics, example_fits = [], [], {}
    for trial, trial_seed in enumerate(np.random.SeedSequence(seed).spawn(repeats), 1):
        shot_seed, design_seed = trial_seed.spawn(2)
        requests = latin_hypercube_stresses(grid, total_shots, np.random.default_rng(design_seed))
        designs = {}
        for method, policy in (
            ("Active learning", "expected-reduction"), ("Bayesian optimization", "expected-improvement"),
        ):
            shot_rng = np.random.default_rng(shot_seed)
            designs[method], _, _, _ = run_stress_learning(
                grid, lambda command: twin.simulate_shot(command.angle_deg, shot_rng),
                policy=policy, tolerance=None, query_budget=query_budget,
            )

        lhs_rng = np.random.default_rng(shot_seed)
        lhs = []
        for count, stress in enumerate(requests, 1):
            command = plan_stress_shot(stress)
            result = twin.simulate_shot(command.angle_deg, lhs_rng)
            lhs.append(record_stress_shot(command, result, count, max(0, count - SEED_SHOTS)))

        designs["Latin hypercube"] = pd.DataFrame(lhs)
        for method, shots in designs.items():
            metrics, fit = evaluate_spall(shots, reference)
            all_metrics.append(metrics.assign(method=method, trial=trial))
            all_shots.append(shots.assign(method=method, trial=trial))
            if trial == 1:
                example_fits[method] = fit
    return pd.concat(all_shots, ignore_index=True), pd.concat(all_metrics, ignore_index=True), example_fits


def plot_stress_response(shots, reference, fits, path):
    fig, axes = plt.subplots(2, len(METHOD_COLORS), figsize=(16, 7.1), sharex=True, sharey="row",
                             constrained_layout=True)
    fig.suptitle("HELIX twin response versus achieved shock stress · First paired run", fontweight="bold")
    example = shots.loc[shots["trial"].eq(1)]
    for col, (method, color) in enumerate(METHOD_COLORS.items()):
        strength_ax, rate_ax = axes[:, col]
        selected = example.loc[example["method"].eq(method)]
        usable = selected["Usable_Spall_Label"]
        spall, missing = selected.loc[usable], selected.loc[~usable]
        fit = fits[method]
        strength_ax.plot(reference[twin.STRESS], reference[twin.SPALL], "--", color=REFERENCE_COLOR,
                         label="Nominal twin")
        strength_ax.fill_between(fit[twin.STRESS], fit["mean"] - 1.96 * fit["sd"],
                                 fit["mean"] + 1.96 * fit["sd"], color=color, alpha=0.16,
                                 label="95% latent GP band")
        strength_ax.plot(fit[twin.STRESS], fit["mean"], color=color, lw=1.7, label="GP mean")
        strength_ax.errorbar(spall[twin.STRESS], spall[twin.SPALL], xerr=spall[twin.STRESS_SD],
                             yerr=spall[twin.SPALL_SD], fmt="o", color=color, ms=4, alpha=0.8,
                             label="Resolved spall ±1 SD")
        strength_ax.scatter(missing[twin.STRESS], np.full(len(missing), 0.06),
                            transform=strength_ax.get_xaxis_transform(), marker="x",
                            color=REFERENCE_COLOR, label="No usable spall")
        strength_ax.set_title(f"{method} · {len(spall)} of {len(selected)} usable spall shots")
        strength_ax.legend(loc="best", frameon=False, fontsize=8)

        rate_ax.plot(reference[twin.STRESS], reference[twin.STRAIN] / 1e6, "--", color=REFERENCE_COLOR,
                     label="Nominal twin")
        for group, marker, point_color, label in (
            (spall, "o", color, "Rate with usable spall"),
            (missing, "x", REFERENCE_COLOR, "Rate without usable spall"),
        ):
            data = group.dropna(subset=[twin.STRESS, twin.STRAIN])
            rate_ax.errorbar(data[twin.STRESS], data[twin.STRAIN] / 1e6, xerr=data[twin.STRESS_SD],
                             yerr=data[twin.STRAIN_SD] / 1e6, fmt=marker, color=point_color,
                             ms=4, alpha=0.8, label=label)
        rate_ax.set_xlabel("Achieved peak shock stress (GPa)")
        rate_ax.legend(loc="best", frameon=False, fontsize=8)

    axes[0, 0].set_ylabel("Spall strength (GPa)")
    axes[1, 0].set_ylabel("Tensile strain rate (10⁶ s⁻¹)")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def plot_comparison(metrics, path):
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.5), sharex=True, constrained_layout=True)
    repeats, budget = metrics["trial"].nunique(), metrics["attempted_shots"].max()
    fig.suptitle(f"Sampling the HELIX twin · {repeats} paired runs · {budget} shots per method",
                 fontweight="bold")
    panels = (
        ("nominal_rmse_gpa", "Spall prediction error", "RMSE vs. nominal twin (GPa)"),
        ("reference_in_gp_band_percent", "GP interval coverage", "Nominal curve inside GP band (%)"),
        ("usable_spall_shots", "Spall measurements", "Usable spall shots"),
        ("best_observed_spall_gpa", "Peak search", "Highest reported strength (GPa)"),
    )
    for ax, (field, title, ylabel) in zip(axes.flat, panels):
        for method, color in METHOD_COLORS.items():
            selected = metrics.loc[metrics["method"].eq(method)]
            quartiles = selected.groupby("attempted_shots")[field].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(quartiles.index, quartiles[0.5], "o-", color=color, ms=3, label=method)
            ax.fill_between(quartiles.index, quartiles[0.25], quartiles[0.75], color=color, alpha=0.16)
        ax.set(title=title, ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(title="Median and middle 50%", frameon=False, fontsize=8, title_fontsize=8)
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_ylim(0, 105)
    axes[0, 1].axhline(95, ls=":", color=REFERENCE_COLOR, lw=1)
    axes[1, 0].set_ylim(bottom=0)
    axes[1, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes[1]:
        ax.set_xlabel("Attempted shots")
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-range", type=float, nargs=2, metavar=("MIN_GPA", "MAX_GPA"))
    parser.add_argument("--query-budget", type=int, default=15, help="Additional shots after the first five")
    parser.add_argument("--repeats", type=int, default=20, help="Number of paired simulated runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "lmi_stress_policy_comparison")
    args = parser.parse_args()
    calibrated_low, calibrated_high = calibrated_stress_range()
    low, high = args.stress_range or (calibrated_low, calibrated_high)
    if not calibrated_low <= low < high <= calibrated_high:
        parser.error(f"Stress range must increase within {calibrated_low:.6f}–{calibrated_high:.6f} GPa.")
    if args.query_budget < 0 or args.repeats < 1 or args.seed < 0:
        parser.error("Use a nonnegative budget and seed and at least one repeat.")

    total_shots = SEED_SHOTS + args.query_budget
    grid = np.linspace(low, high, max(41, 2 * total_shots + 1))
    edges = np.linspace(low, high, 201)
    test_stress = (edges[:-1] + edges[1:]) / 2
    reference = pd.DataFrame([twin.nominal_shot(plan_stress_shot(p).angle_deg) for p in test_stress])
    defined = reference[twin.SPALL].notna()
    if not defined.any():
        parser.error("Choose a stress range that includes nominal spall so the GP can be evaluated.")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        shots, metrics, fits = run_comparison(
            grid, reference, query_budget=args.query_budget, repeats=args.repeats, seed=args.seed,
        )
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    shots.to_csv(output / "shots.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    plot_stress_response(shots, reference, fits, output / "stress_response.png")
    plot_comparison(metrics, output / "sampling_comparison.png")
    run = {
        "source": "offline HELIX twin, 100 µm Al flyer and 508 µm C110-H02 Cu",
        "seed": args.seed,
        "paired_runs": args.repeats,
        "attempted_shots_per_method": total_shots,
        "methods": list(METHOD_COLORS),
        "requested_stress_range_gpa": [low, high],
        "design_grid_size": len(grid),
        "nominal_spall_test_points": int(defined.sum()),
        "nominal_spall_test_stress_range_gpa": reference.loc[defined, twin.STRESS].agg(["min", "max"]).tolist(),
        "gp_convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
    }
    (output / "run.json").write_text(json.dumps(run, allow_nan=False, indent=2) + "\n")
    print(f"Results from {args.repeats} paired runs in {output}")


if __name__ == "__main__":
    main()
