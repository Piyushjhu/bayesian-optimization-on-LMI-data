"""Run a closed-loop active-learning toy against simulated HELIX shot summaries."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ML_operations.src.latent_gp import LatentGP

if __package__:
    from . import lmi_digital_twin as twin
else:
    import lmi_digital_twin as twin

ROOT = Path(__file__).resolve().parents[1]
SEED_SHOTS = 5
POLICIES = ("epistemic", "expected-reduction")
TARGETS = {
    "spall": (twin.SPALL, twin.SPALL_SD, "Spall strength (GPa)", 0.04),
    "stress": (twin.STRESS, twin.STRESS_SD, "Peak shock stress (GPa)", 0.20),
    "strain": (twin.STRAIN, twin.STRAIN_SD, "Tensile strain rate (s⁻¹)", 8e4),
}


def usable_label_probability(grid, shot_angles, usable, *, bandwidth=None):
    """Estimate the chance of a usable label using nearby returned shots."""
    if bandwidth is None:
        bandwidth = (grid[-1] - grid[0]) / (SEED_SHOTS - 1)
    weights = np.exp(-0.5 * ((grid[:, None] - shot_angles) / bandwidth)**2)
    # One prior shot split evenly between the two outcomes keeps both possible.
    return (weights @ usable + 0.5) / (weights.sum(axis=1) + 1.0)


def nominal_reference(grid, value_col):
    return np.array([twin.nominal_shot(float(angle))[value_col] for angle in grid], dtype=float)


def run_toy(grid, target, tolerance, query_budget, seed, policy="epistemic"):
    if policy not in POLICIES:
        raise ValueError(f"Unknown toy policy: {policy}")
    value_col, std_col, _, _ = TARGETS[target]
    rng = np.random.default_rng(seed)
    available = np.ones(len(grid), dtype=bool)
    shots, history, predictions = [], [], []

    def acquire(index, query, requested_std):
        shot = twin.simulate_shot(float(grid[index]), rng)
        shots.append({"Query": query, "Requested_Epistemic_SD": requested_std, **shot})
        available[index] = False

    for index in np.linspace(0, len(grid) - 1, SEED_SHOTS, dtype=int):
        acquire(index, query=0, requested_std=None)

    for completed in range(query_budget + 1):
        valid = [shot for shot in shots if shot[value_col] is not None]
        if len(valid) < 2:
            stop_reason = "insufficient_valid_seed_shots"
            break

        x = np.array([shot[twin.ANGLE_COLUMN] for shot in valid])[:, None]
        y = np.array([shot[value_col] for shot in valid])
        measurement_sd = np.array([shot[std_col] for shot in valid])
        gp = LatentGP().fit(x, y, response_std=measurement_sd)
        mean, sd = gp.predict(grid[:, None])
        max_sd = float(sd.max())
        missing = len(shots) - len(valid)
        history.append({
            "queries_completed": completed, "shots": len(shots), "valid_labels": len(valid),
            "missing_labels": missing, "max_epistemic_sd": max_sd,
            "mean_epistemic_variance": float(np.mean(sd**2)),
        })
        current = pd.DataFrame({
            "queries_completed": completed, "waveplate_angle_deg": grid,
            "predicted_mean": mean, "epistemic_sd": sd, "available": available.copy(),
        })
        score = sd
        if policy == "expected-reduction":
            probability = usable_label_probability(
                grid, np.array([shot[twin.ANGLE_COLUMN] for shot in shots]),
                np.array([shot[value_col] is not None for shot in shots]),
            )
            reduction = gp.expected_variance_reduction(
                grid[:, None], grid[:, None], response_std=np.median(measurement_sd)
            )
            score = probability * reduction
            current["usable_label_probability"] = probability
            current["expected_mean_variance_reduction"] = score
        predictions.append(current)

        # A GP uncertainty bound cannot certify coverage of angles with a missing
        # response. For those runs, keep the missing results visible in the log.
        if max_sd <= tolerance and missing == 0:
            stop_reason = "uncertainty_tolerance"
            break
        if completed == query_budget:
            stop_reason = "query_budget"
            break
        if not available.any():
            stop_reason = "candidate_grid_exhausted"
            break
        index = int(np.argmax(np.where(available, score, -np.inf)))
        acquire(index, query=completed + 1, requested_std=float(sd[index]))

    prediction_columns = ["queries_completed", "waveplate_angle_deg", "predicted_mean", "epistemic_sd", "available"]
    if policy == "expected-reduction":
        prediction_columns.extend(["usable_label_probability", "expected_mean_variance_reduction"])
    prediction = pd.concat(predictions, ignore_index=True) if predictions else pd.DataFrame(columns=prediction_columns)
    metrics = pd.DataFrame(history, columns=[
        "queries_completed", "shots", "valid_labels", "missing_labels",
        "max_epistemic_sd", "mean_epistemic_variance",
    ])
    # Evaluate against the nominal twin only after all query decisions.
    reference = nominal_reference(grid, value_col)
    defined = np.isfinite(reference)
    metrics["nominal_rmse"] = np.nan
    if predictions and defined.any():
        errors = prediction["predicted_mean"].to_numpy().reshape(-1, len(grid))[:, defined] - reference[defined]
        metrics["nominal_rmse"] = np.sqrt(np.mean(errors**2, axis=1))
    return pd.DataFrame(shots), metrics, prediction, stop_reason


def plot_run(grid, shots, history, prediction, target, tolerance, path, policy="epistemic"):
    value_col, _, label, _ = TARGETS[target]
    observed = shots[value_col].notna()
    reference = nominal_reference(grid, value_col)
    fig, (fit_ax, metric_ax) = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
    fig.suptitle("LMI digital twin · 100 µm Al flyer and 0.508 mm C110-H02 Cu", fontweight="bold")

    fit_ax.plot(grid, reference, ls="--", color="#58616A", label="Nominal synthetic response")
    if not prediction.empty:
        final = prediction.loc[prediction["queries_completed"].eq(prediction["queries_completed"].max())]
        # Use the nominal curve to show where the reference has a label.
        defined = np.isfinite(reference)
        mean = final["predicted_mean"].to_numpy()
        sd = final["epistemic_sd"].to_numpy()
        fit_ax.plot(grid, np.where(defined, mean, np.nan), lw=2, color="#215D9C", label="Final GP mean")
        fit_ax.fill_between(grid, mean - 1.96 * sd, mean + 1.96 * sd, where=defined,
                            color="#215D9C", alpha=0.14, label="95% latent GP band")
    fit_ax.scatter(shots.loc[observed, twin.ANGLE_COLUMN], shots.loc[observed, value_col],
                   color="#215D9C", s=20, label="Observed labels", zorder=3)
    if not observed.all():
        missing = shots.loc[~observed, twin.ANGLE_COLUMN]
        fit_ax.scatter(missing, np.full(len(missing), 0.05), color="#9A4A13", marker="x",
                       transform=fit_ax.get_xaxis_transform(), label="No label returned")
    pad = 0.02 * (grid[-1] - grid[0])
    fit_ax.set(xlabel="Waveplate angle (°)", ylabel=label, xlim=(grid[0] - pad, grid[-1] + pad))
    fit_ax.set_title("Expected variance reduction" if policy == "expected-reduction" else "Epistemic sampling")
    fit_ax.legend(frameon=False, fontsize=9)

    metric_ax.plot(history["queries_completed"], history["max_epistemic_sd"],
                   color="#215D9C", marker="o", ms=3, label="Maximum on requested grid")
    metric_ax.axhline(tolerance, ls="--", color="#9A4A13", label="Uncertainty tolerance")
    units = label.rsplit(" (", 1)[-1].rstrip(")")
    metric_ax.set(xlabel="Queries completed after seed shots", ylabel=f"Epistemic SD ({units})", ylim=(0, None))
    metric_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    metric_ax.legend(frameon=False, fontsize=9)
    if history.empty:
        metric_ax.text(0.5, 0.6, "Fewer than two valid seed labels", transform=metric_ax.transAxes, ha="center")
    for ax in (fit_ax, metric_ax):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, default="spall")
    parser.add_argument("--policy", choices=POLICIES, default="epistemic",
                        help="Choose maximum local uncertainty or expected reduction across the angle grid")
    parser.add_argument("--angle-range", type=float, nargs=2, metavar=("MIN_DEG", "MAX_DEG"),
                        default=(twin.ANGLE_MIN, twin.ANGLE_MAX))
    parser.add_argument("--tolerance", type=float, help="Maximum epistemic SD in the target units")
    parser.add_argument("--query-budget", type=int, default=15, help="Number of requests after five seed shots")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Defaults to a separate directory for each policy")
    args = parser.parse_args()
    low, high = args.angle_range
    if not twin.ANGLE_MIN <= low < high <= twin.ANGLE_MAX:
        parser.error("The angle range must increase and lie within 30–40 degrees.")
    if args.query_budget < 0 or args.seed < 0:
        parser.error("The query budget and RNG seed must be nonnegative.")
    value_col, _, label, default_tolerance = TARGETS[args.target]
    tolerance = default_tolerance if args.tolerance is None else args.tolerance
    if not np.isfinite(tolerance) or tolerance <= 0:
        parser.error("The tolerance must be finite and positive.")
    if args.output_dir is None:
        run_name = "lmi_twin_expected_reduction" if args.policy == "expected-reduction" else "lmi_twin"
        args.output_dir = ROOT / "runs" / run_name

    grid = np.linspace(low, high, 41)
    shots, history, prediction, reason = run_toy(
        grid, args.target, tolerance, args.query_budget, args.seed, policy=args.policy
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    shots.to_csv(args.output_dir / "shots.csv", index=False)
    history.to_csv(args.output_dir / "metrics.csv", index=False)
    prediction.to_csv(args.output_dir / "predictions.csv", index=False)
    run = {
        "target": label, "policy": args.policy, "angle_range_deg": [low, high], "design_grid_size": len(grid),
        "tolerance": tolerance, "seed": args.seed, "query_budget": args.query_budget,
        "shots": len(shots), "valid_labels": int(shots[value_col].notna().sum()),
        "missing_labels": int(shots[value_col].isna().sum()),
        "max_epistemic_sd": None if history.empty else float(history["max_epistemic_sd"].iloc[-1]),
        "stop_reason": reason,
    }
    (args.output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    plot_run(
        grid, shots, history, prediction, args.target, tolerance, args.output_dir / "active_learning.png",
        policy=args.policy,
    )
    print(f"{reason} after {run['shots']} shots with {run['valid_labels']} valid labels")
    print(f"Results in {args.output_dir}")


if __name__ == "__main__":
    main()
