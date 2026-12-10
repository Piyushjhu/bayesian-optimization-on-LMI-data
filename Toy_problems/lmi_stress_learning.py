"""Learn copper spall strength by requesting shock stress from the offline HELIX twin."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ML_operations.src.latent_gp import LatentGP

from . import lmi_digital_twin as twin
from .lmi_active_learning import POLICIES, SEED_SHOTS, TARGETS, usable_label_probability
from .lmi_stress_control import calibrated_stress_range, forecast_achieved_stress, plan_stress_shot

ROOT = Path(__file__).resolve().parents[1]
REQUESTED_STRESS = "Requested_Shock_Stress_GPa"
COMMANDED_ANGLE = "Commanded_Waveplate_Angle_deg"
PLANNED_SPEED = "Planned_Flyer_Velocity_m_s"
STRESS_POLICIES = (*POLICIES, "expected-improvement")


def record_stress_shot(command, result, shot_number, query):
    """Attach the requested setting and spall-label status to a shot summary."""
    reported = result.get(twin.STRESS)
    values = np.array([reported, result.get(twin.SPALL), result.get(twin.SPALL_SD)], dtype=float)
    return {
        **result,
        "Shot": shot_number,
        "Query": query,
        REQUESTED_STRESS: command.target_stress_gpa,
        COMMANDED_ANGLE: command.angle_deg,
        PLANNED_SPEED: command.flyer_speed_m_s,
        "Stress_Target_Error_GPa": None if reported is None else reported - command.target_stress_gpa,
        "Usable_Spall_Label": bool(np.isfinite(values).all() and values[-1] >= 0),
    }


def run_stress_learning(grid, run_shot, *, policy, tolerance, query_budget):
    """Fit spall versus reported stress. Use a None tolerance for a fixed shot budget."""
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or len(grid) < SEED_SHOTS or not np.all(np.diff(grid) > 0):
        raise ValueError("Use an increasing stress grid with at least five points.")
    if policy not in STRESS_POLICIES or query_budget < 0:
        raise ValueError("Use a supported policy and a nonnegative query budget.")
    commands = [plan_stress_shot(stress) for stress in grid]
    forecast = np.array([forecast_achieved_stress(command) for command in commands])
    forecast_points = forecast.reshape(-1)
    p10, p50, p90 = np.quantile(forecast, [0.1, 0.5, 0.9], axis=1)
    bandwidth = (grid[-1] - grid[0]) / (SEED_SHOTS - 1)
    features = grid[:, None]
    settings = pd.DataFrame({
        "requested_stress_gpa": grid,
        "commanded_angle_deg": [command.angle_deg for command in commands],
        "planned_flyer_speed_m_s": [command.flyer_speed_m_s for command in commands],
        "achieved_stress_p10_gpa": p10,
        "achieved_stress_p50_gpa": p50,
        "achieved_stress_p90_gpa": p90,
    })
    shots, metrics, predictions = [], [], []

    def acquire(index, query):
        command = commands[index]
        shots.append(record_stress_shot(command, run_shot(command), len(shots) + 1, query))

    for index in np.linspace(0, len(grid) - 1, SEED_SHOTS, dtype=int):
        acquire(index, query=0)

    for completed in range(query_budget + 1):
        achieved = np.array([shot.get(twin.STRESS) for shot in shots], dtype=float)
        strength = np.array([shot.get(twin.SPALL) for shot in shots], dtype=float)
        strength_sd = np.array([shot.get(twin.SPALL_SD) for shot in shots], dtype=float)
        has_stress = np.isfinite(achieved)
        usable = np.array([shot["Usable_Spall_Label"] for shot in shots])
        probability = usable_label_probability(
            forecast_points, achieved[has_stress], usable[has_stress], bandwidth=bandwidth,
        ).reshape(forecast.shape)
        label_chance = probability.mean(axis=1)
        score = label_chance.copy()
        score_type = "usable_label_probability"
        mean = sd = np.full(len(grid), np.nan)
        lower = achieved[usable].min() if usable.any() else np.nan
        upper = achieved[usable].max() if usable.any() else np.nan
        covered = bool(lower <= grid[0] and upper >= grid[-1])

        if usable.sum() >= 2:
            gp = LatentGP().fit(achieved[usable, None], strength[usable], response_std=strength_sd[usable])
            mean, sd = gp.predict(features)
            score = sd
            score_type = "epistemic_sd"
            if policy == "expected-reduction":
                reduction = gp.expected_variance_reduction(
                    forecast_points[:, None], features, response_std=np.median(strength_sd[usable]),
                ).reshape(forecast.shape)
                score = (probability * reduction).mean(axis=1)
                score_type = "expected_mean_variance_reduction"
            elif policy == "expected-improvement":
                gain = gp.expected_improvement(forecast_points[:, None], strength[usable].max())
                score = (probability * gain.reshape(forecast.shape)).mean(axis=1)
                score_type = "expected_spall_improvement"
        else:
            # Collect more labels before fitting the GP. Try settings not yet requested when possible.
            untried = ~np.isin(grid, [shot[REQUESTED_STRESS] for shot in shots])
            if untried.any():
                score[~untried] = np.nan

        max_sd = float(np.max(sd))
        metrics.append({
            "queries_completed": completed,
            "shots": len(shots),
            "valid_labels": int(usable.sum()),
            "missing_labels": int((~usable).sum()),
            "min_usable_stress_gpa": lower,
            "max_usable_stress_gpa": upper,
            "requested_range_bracketed": covered,
            "max_epistemic_sd_gpa": max_sd,
        })
        predictions.append(settings.assign(
            queries_completed=completed, predicted_spall_gpa=mean, epistemic_sd_gpa=sd,
            usable_label_probability=label_chance, acquisition_score=score, acquisition_basis=score_type,
        ))
        if tolerance is not None and covered and max_sd <= tolerance:
            reason = "uncertainty_tolerance"
            break
        if completed == query_budget:
            reason = "query_budget" if usable.sum() >= 2 else "insufficient_usable_labels"
            break
        acquire(int(np.nanargmax(score)), query=completed + 1)

    return pd.DataFrame(shots), pd.DataFrame(metrics), pd.concat(predictions, ignore_index=True), reason


def nominal_spall_curve(grid):
    """Evaluate the synthetic reference after the acquisition loop."""
    return np.array([twin.nominal_shot(plan_stress_shot(stress).angle_deg)[twin.SPALL] for stress in grid], dtype=float)


def add_nominal_error(history, predictions, reference):
    defined = np.isfinite(reference)
    history["nominal_rmse_gpa"] = np.nan
    if defined.any():
        estimates = predictions["predicted_spall_gpa"].to_numpy().reshape(-1, len(reference))
        history["nominal_rmse_gpa"] = np.sqrt(np.mean((estimates[:, defined] - reference[defined])**2, axis=1))


def plot_run(grid, shots, metrics, predictions, reference, tolerance, path):
    fig, (fit, tracking, uncertainty) = plt.subplots(1, 3, figsize=(14.6, 4.45), constrained_layout=True)
    fig.suptitle("Stress-directed HELIX twin · 100 µm Al flyer and 0.508 mm C110-H02 Cu", fontweight="bold")
    final = predictions.loc[predictions["queries_completed"].eq(metrics.iloc[-1]["queries_completed"])]
    usable = shots["Usable_Spall_Label"]
    points = shots.loc[usable]
    missing = shots.loc[shots[twin.STRESS].notna() & ~usable]
    plotted_stress = np.r_[grid, shots[twin.STRESS].dropna()]
    pad = 0.025 * np.ptp(plotted_stress)
    support = (grid >= metrics.iloc[-1]["min_usable_stress_gpa"]) & (grid <= metrics.iloc[-1]["max_usable_stress_gpa"])
    mean = final["predicted_spall_gpa"].to_numpy(dtype=float)
    sd = final["epistemic_sd_gpa"].to_numpy(dtype=float)

    fit.plot(grid, reference, "--", color="#58616A", label="Nominal twin")
    fit.plot(grid, np.where(support, mean, np.nan), color="#215D9C", label="GP mean")
    fit.fill_between(grid, mean - 1.96 * sd, mean + 1.96 * sd, where=support,
                     color="#215D9C", alpha=0.15, label="95% latent GP band")
    fit.errorbar(points[twin.STRESS], points[twin.SPALL], xerr=points[twin.STRESS_SD],
                 yerr=points[twin.SPALL_SD], fmt="o", ms=4, color="#215D9C", alpha=0.8, label="Usable shots ±1 SD")
    fit.scatter(missing[twin.STRESS], np.full(len(missing), 0.05), transform=fit.get_xaxis_transform(),
                marker="x", color="#9A4A13", label="Unusable spall result")
    fit.set(xlabel="Achieved peak shock stress (GPa)", ylabel="Spall strength (GPa)", title="Spall map",
            xlim=(plotted_stress.min() - pad, plotted_stress.max() + pad))
    fit.legend(frameon=False, fontsize=8)

    tracking.plot(grid, grid, ":", lw=1.2, color="#58616A", label="Exact delivery")
    tracking.fill_between(grid, final["achieved_stress_p10_gpa"], final["achieved_stress_p90_gpa"],
                          color="#215D9C", alpha=0.12, label="Calibration forecast, 10th–90th percentile")
    tracking.errorbar(points[REQUESTED_STRESS], points[twin.STRESS], yerr=points[twin.STRESS_SD],
                      fmt="o", ms=4, color="#215D9C", alpha=0.8, label="Usable shots")
    tracking.scatter(missing[REQUESTED_STRESS], missing[twin.STRESS], marker="x", color="#9A4A13",
                     label="Unusable spall result")
    tracking.set(xlabel="Requested shock stress (GPa)", ylabel="Achieved peak shock stress (GPa)",
                 title="Stress delivery")
    tracking.legend(frameon=False, fontsize=8)

    uncertainty.plot(metrics["queries_completed"], metrics["max_epistemic_sd_gpa"],
                     "o-", ms=3, color="#215D9C", label="Maximum across stress grid")
    uncertainty.axhline(tolerance, ls="--", color="#9A4A13", label="Tolerance")
    uncertainty.set(xlabel="Queries after seed shots", ylabel="Epistemic SD of spall strength (GPa)",
                    title="Uncertainty", ylim=(0, None))
    uncertainty.xaxis.set_major_locator(MaxNLocator(integer=True))
    uncertainty.legend(frameon=False, fontsize=8)
    for ax in (fit, tracking, uncertainty):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress-range", nargs=2, type=float, metavar=("MIN_GPA", "MAX_GPA"),
                        help="Shock-stress grid limits, defaulting to the full nominal calibration")
    parser.add_argument("--policy", choices=POLICIES, default="expected-reduction")
    parser.add_argument("--tolerance", type=float, default=TARGETS["spall"][3],
                        help="Maximum epistemic SD of spall strength in GPa")
    parser.add_argument("--query-budget", type=int, default=15, help="Number of requests after five seed shots")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    calibrated_low, calibrated_high = calibrated_stress_range()
    low, high = args.stress_range or (calibrated_low, calibrated_high)
    if not calibrated_low <= low < high <= calibrated_high:
        parser.error(f"--stress-range must increase within {calibrated_low:.6f}–{calibrated_high:.6f} GPa.")
    if not np.isfinite(args.tolerance) or args.tolerance <= 0:
        parser.error("--tolerance must be finite and positive.")
    if args.query_budget < 0 or args.seed < 0:
        parser.error("--query-budget and --seed must be nonnegative.")

    grid = np.linspace(low, high, 41)
    rng = np.random.default_rng(args.seed)

    def simulate(command):
        return twin.simulate_shot(command.angle_deg, rng)

    shots, metrics, predictions, reason = run_stress_learning(
        grid, simulate, policy=args.policy, tolerance=args.tolerance, query_budget=args.query_budget,
    )
    reference = nominal_spall_curve(grid)
    add_nominal_error(metrics, predictions, reference)
    default_run = "lmi_stress_learning" if args.policy == "expected-reduction" else "lmi_stress_learning_epistemic"
    output = args.output_dir or ROOT / "runs" / default_run
    output.mkdir(parents=True, exist_ok=True)
    shots.to_csv(output / "shots.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)
    final = metrics.iloc[-1]
    run = {
        "source": "offline HELIX shot-summary twin", "policy": args.policy,
        "target_stress_range_gpa": [low, high], "design_grid_size": len(grid),
        "training_input": twin.STRESS, "training_response": twin.SPALL,
        "tolerance_gpa": args.tolerance, "seed": args.seed, "query_budget": args.query_budget,
        "shots": int(final["shots"]), "valid_labels": int(final["valid_labels"]),
        "missing_labels": int(final["missing_labels"]),
        "requested_range_bracketed": bool(final["requested_range_bracketed"]), "stop_reason": reason,
    }
    for field in ("min_usable_stress_gpa", "max_usable_stress_gpa", "max_epistemic_sd_gpa", "nominal_rmse_gpa"):
        run[field] = float(final[field]) if np.isfinite(final[field]) else None
    (output / "run.json").write_text(json.dumps(run, allow_nan=False, indent=2) + "\n")
    plot_run(grid, shots, metrics, predictions, reference, args.tolerance, output / "active_learning.png")
    print(f"{reason} after {run['shots']} shots with {run['valid_labels']} usable spall results")
    print(f"Results in {output}")


if __name__ == "__main__":
    main()
