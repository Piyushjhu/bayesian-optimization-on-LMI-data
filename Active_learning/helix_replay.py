"""Replay archived HELIX shots using Latin hypercube, active learning, and BO."""

import argparse
import hashlib
import json
from pathlib import Path
import warnings

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning

from ML_operations.src.latent_gp import LatentGP

ROOT = Path(__file__).resolve().parents[1]
SHOT_ID = "PDV_FileName"
SPECIMEN = "Sample_ID"
ANGLE = "Waveplate_Angle (Degrees)"
STRESS = "Peak_Shock_Stress_GPa"
SPALL = "Spall_Strength_GPa"
SPALL_SD = "Spall_Strength_Unc_GPa"
STRAIN = "Spall_StrainRate_s^-1"
ACCEPTED = "Spall_OK"
POLICIES = {"Latin hypercube": "#A45513", "Active learning": "#215D9C", "Bayesian optimization": "#7C3D91"}


def load_shots(path):
    frame = pd.read_csv(path, dtype={SHOT_ID: "string", SPECIMEN: "string"})
    numeric = [ANGLE, STRESS, SPALL, SPALL_SD, STRAIN]
    required = {*numeric, SHOT_ID, SPECIMEN, ACCEPTED, "Sample material", "Flyer_material",
                "Flyer_Thickness (um)", "Target_Thickness_um"}
    if missing := required.difference(frame):
        raise ValueError(f"Missing HELIX CSV columns: {', '.join(sorted(missing))}")
    shot_ids = frame[SHOT_ID].str.strip()
    selected = (
        frame["Sample material"].eq("Cu") & frame["Flyer_material"].eq("Al")
        & pd.to_numeric(frame["Flyer_Thickness (um)"], errors="coerce").eq(100)
        & pd.to_numeric(frame["Target_Thickness_um"], errors="coerce").eq(500)
        & shot_ids.notna() & shot_ids.ne("")
    )
    shots = frame.loc[selected].copy()
    shots[SHOT_ID] = shot_ids.loc[selected]
    shots[SPECIMEN] = shots[SPECIMEN].str.strip()
    shots["Archived_Spall_Value"] = shots[SPALL]
    shots[numeric] = shots[numeric].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    flags = shots[ACCEPTED].astype("string").str.strip().str.lower()
    if not flags.isin(["true", "false"]).all():
        raise ValueError("Spall_OK must be true or false for each archived shot.")
    shots[ACCEPTED] = flags.eq("true").astype(bool)
    accepted = shots.loc[shots[ACCEPTED]]
    if (accepted[[STRESS, SPALL, SPALL_SD]].isna().any().any()
            or (accepted[[STRESS, SPALL]] <= 0).any().any() or (accepted[SPALL_SD] < 0).any()):
        raise ValueError("An accepted shot has missing or invalid stress, strength, or strength uncertainty.")
    shots.loc[~shots[ACCEPTED], [SPALL, SPALL_SD]] = np.nan
    if (shots.empty or shots[SHOT_ID].duplicated().any() or shots[ANGLE].isna().any()
            or shots[SPECIMEN].isna().any() or shots[SPECIMEN].eq("").any()):
        raise ValueError("Replay needs unique acquired shot IDs, specimen IDs, and recorded angles.")
    return shots.set_index(SHOT_ID)


def adaptive_angle(policy, angles, observed, gp, reference, rng):
    """Rank available angles using only outcomes from already revealed shots."""
    scores, diagnostics = {}, {}
    for angle in angles:
        seen = observed.loc[observed[ANGLE].eq(angle)]
        stress = seen[STRESS].dropna().to_numpy()[:, None]
        label_chance = (seen[ACCEPTED].sum() + 0.5) / (len(seen) + 1)
        if not len(stress):
            # Repeat a setting if its shared seed never returned a peak stress.
            return angle, {"selection_rule": "stress calibration"}
        if gp is None:
            score = label_chance
            rule = "usable-label probability"
        elif policy == "Active learning":
            spall_sd = observed.loc[observed[ACCEPTED], SPALL_SD].median()
            gain = gp.expected_variance_reduction(stress, reference, response_std=spall_sd)
            score = label_chance * gain.mean()
            rule = "expected variance reduction"
        else:
            gain = gp.expected_improvement(stress, observed[SPALL].max())
            score = label_chance * gain.mean()
            rule = "expected improvement"
        scores[angle] = score
        diagnostics[angle] = {
            "selection_rule": rule, "selection_score": score,
            "forecast_peak_stress_gpa": stress.mean(), "usable_label_probability": label_chance,
        }
    best = max(scores.values())
    tied = [angle for angle, score in scores.items() if np.isclose(score, best, rtol=1e-9, atol=1e-12)]
    angle = rng.choice(tied)
    return angle, diagnostics[angle]


def replay_policy(policy, pool, test, queues, lhs_schedule, budget, rng):
    seed_ids = [ids[0] for ids in queues.values()]
    seen_ids = seed_ids.copy()
    counts = dict.fromkeys(queues, 1)
    seeds = pool.loc[seed_ids]
    reference = np.linspace(seeds[STRESS].min(), seeds[STRESS].max(), 41)[:, None]
    metrics = []
    selections = [
        pool.loc[shot].to_dict() | {SHOT_ID: shot, "attempted_shots": i, "selection_rule": "shared initial shot"}
        for i, shot in enumerate(seed_ids, 1)
    ]
    for count in range(len(seed_ids), budget + 1):
        observed = pool.loc[seen_ids]
        usable = observed.loc[observed[ACCEPTED]]
        gp = None
        rmse = coverage = np.nan
        if len(usable) >= 2:
            gp = LatentGP().fit(usable[[STRESS]].to_numpy(), usable[SPALL], usable[SPALL_SD])
            mean, sd = gp.predict_observation(test[[STRESS]].to_numpy(), test[SPALL_SD].to_numpy())
            error = np.abs(mean - test[SPALL].to_numpy())
            rmse = np.sqrt(np.mean(error**2))
            coverage = 100 * np.mean(error <= 1.96 * sd)
        metrics.append({
            "attempted_shots": count, "usable_spall_shots": len(usable),
            "holdout_rmse_gpa": rmse, "holdout_coverage_percent": coverage,
            "best_revealed_spall_gpa": usable[SPALL].max(),
        })
        if count == budget:
            break
        if policy == "Latin hypercube":
            angle = lhs_schedule[count - len(seed_ids)]
            details = {"selection_rule": "preplanned angle"}
        else:
            available = [angle for angle, n in counts.items() if n < len(queues[angle])]
            angle, details = adaptive_angle(policy, available, observed, gp, reference, rng)
        shot = queues[angle][counts[angle]]
        counts[angle] += 1
        seen_ids.append(shot)
        selections.append(pool.loc[shot].to_dict() | details | {SHOT_ID: shot, "attempted_shots": count + 1})
    return metrics, selections


def run_comparison(shots, repeats, budget, seed):
    rng = np.random.default_rng(seed)
    metrics, selections, folds = [], [], []
    for specimen, holdout in shots.groupby(SPECIMEN):
        pool = shots.loc[shots[SPECIMEN].ne(specimen)]
        test = holdout.loc[holdout[ACCEPTED]]
        groups = pool.groupby(ANGLE)
        if len(test) < 2 or len(groups) < 2 or not len(groups) < budget <= len(pool):
            raise ValueError(f"Insufficient shots, control settings, or usable holdout labels for {specimen}.")
        folds.append({
            "held_out_specimen": specimen, "pool_shots": len(pool),
            "holdout_shots": len(holdout), "holdout_usable_spall": len(test),
            "highest_pool_strength_gpa": float(pool[SPALL].max()),
        })
        for repeat in range(1, repeats + 1):
            # Each policy sees the same archived repeats within a given angle, in the same order.
            queues = {angle: rng.permutation(shot_ids) for angle, shot_ids in groups.groups.items()}
            lhs_schedule = [
                angle for depth in range(1, max(map(len, queues.values())))
                for angle in rng.permutation(list(queues)) if depth < len(queues[angle])
            ]
            policy_seed = int(rng.integers(2**32))
            for policy in POLICIES:
                history, log = replay_policy(
                    policy, pool, test, queues, lhs_schedule, budget, np.random.default_rng(policy_seed),
                )
                context = {"held_out_specimen": specimen, "repeat": repeat, "policy": policy}
                metrics.extend(context | row for row in history)
                selections.extend(context | row for row in log)
    return pd.DataFrame(metrics), pd.DataFrame(selections), folds


def style_axes(axes):
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)


def plot_comparison(metrics, repeats, budget, path):
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.4), layout="constrained", sharex=True)
    fig.suptitle(f"HELIX archive replay · {repeats} paired replays per held-out specimen · {budget} attempted shots",
                 fontweight="bold")
    panels = (
        ("holdout_rmse_gpa", "Spall map on the held-out specimen", "Prediction RMSE (GPa)"),
        ("usable_spall_shots", "Usable spall measurements", "Number of usable strengths"),
        ("holdout_coverage_percent", "Coverage of the 95% GP prediction interval", "Coverage (%)"),
        ("best_revealed_spall_gpa", "Highest spall strength found", "Best observed strength (GPa)"),
    )
    for ax, (field, title, ylabel) in zip(axes.flat, panels):
        for policy, color in POLICIES.items():
            selected = metrics.loc[metrics["policy"].eq(policy)]
            q = selected.groupby("attempted_shots")[field].quantile([0.25, 0.5, 0.75]).unstack()
            ax.plot(q.index, q[0.5], "o-", color=color, label=policy, lw=1.7, ms=3)
            ax.fill_between(q.index, q[0.25], q[0.75], color=color, alpha=0.14)
        ax.set(title=title, ylabel=ylabel)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0, 0].set_ylim(bottom=0)
    axes[0, 1].set_ylim(bottom=0)
    axes[0, 0].legend(title="Median and middle 50%", frameon=False, fontsize=8)
    axes[1, 0].set_ylim(0, 104)
    axes[1, 0].axhline(95, color="#58616A", linewidth=1, linestyle=":")
    for ax in axes[1]:
        ax.set_xlabel("Attempted shots")
    style_axes(axes)
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def plot_responses(shots, path):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.1), layout="constrained", sharex=True)
    fig.suptitle("Measured HELIX responses · 100 µm Al flyer and 500 µm Cu target", fontweight="bold")
    for specimen, specimen_shots in shots.groupby(SPECIMEN):
        spall = specimen_shots.loc[specimen_shots[ACCEPTED]]
        unresolved = specimen_shots.loc[~specimen_shots[ACCEPTED]]
        points = axes[0].scatter(spall[STRESS], spall[SPALL], label=specimen, s=28, zorder=3)
        color = points.get_facecolor()[0]
        axes[0].scatter(unresolved[STRESS], np.full(len(unresolved), -0.025),
                        transform=axes[0].get_xaxis_transform(), color=color, marker="|", s=50, clip_on=False)
        axes[1].scatter(spall[STRESS], spall[STRAIN] / 1e6, label=specimen, color=color, s=28)
        axes[1].scatter(unresolved[STRESS], unresolved[STRAIN] / 1e6, color=color, marker="x", s=30)
    axes[0].set(title="Spall strength", ylabel="Spall strength (GPa)")
    axes[1].set(title="Tensile strain rate", ylabel="Tensile strain rate (10⁶ s⁻¹)")
    axes[0].scatter([], [], marker="|", color="#58616A", label="Blank strength · stress only")
    axes[1].scatter([], [], marker="x", color="#58616A", label="Rate with blank strength")
    for ax in axes:
        ax.set_xlabel("Achieved peak shock stress (GPa)")
        ax.tick_params(axis="x", pad=7)
        ax.legend(frameon=False, fontsize=8)
    style_axes(axes)
    fig.savefig(path, dpi=190, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "helix_htc2_al100_cu.csv")
    parser.add_argument("--shot-budget", type=int, default=20, help="Attempted shots including shared seeds")
    parser.add_argument("--repeats", type=int, default=20, help="Paired replays per held-out specimen")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "helix_archive_comparison")
    args = parser.parse_args()
    if args.repeats < 1 or args.seed < 0:
        parser.error("Use at least one repeat and a nonnegative seed.")

    try:
        shots = load_shots(args.data)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            metrics, selections, folds = run_comparison(shots, args.repeats, args.shot_budget, args.seed)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn_explicit(warning.message, warning.category, warning.filename, warning.lineno)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    selections.to_csv(output / "selections.csv", index=False)
    plot_comparison(metrics, args.repeats, args.shot_budget, output / "sampling_comparison.png")
    plot_responses(shots, output / "stress_response.png")
    source = args.data.resolve()
    settings = {
        "source": str(source.relative_to(ROOT) if source.is_relative_to(ROOT) else source),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": args.seed, "repeats_per_specimen": args.repeats, "attempted_shots_per_replay": args.shot_budget,
        "archived_acquired_shots": len(shots), "finite_peak_stress_shots": int(shots[STRESS].notna().sum()),
        "usable_spall_labels": int(shots[ACCEPTED].sum()), "finite_tensile_rates": int(shots[STRAIN].notna().sum()),
        "available_angles_deg": sorted(shots[ANGLE].unique().tolist()),
        "folds": folds, "policies": list(POLICIES),
        "gp_convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
    }
    (output / "run.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n")
    print(f"Replayed {len(shots)} HELIX shots from {len(folds)} specimens. Results in {output}")


if __name__ == "__main__":
    main()
