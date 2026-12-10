"""Plot saved active-learning metrics, selected shots, and GP snapshots."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from ML_operations.src.latent_gp import LatentGP

if __package__:
    from .replay import ROOT, SHOT_ID, TARGET, load_pool
else:
    from replay import ROOT, SHOT_ID, TARGET, load_pool

POLICIES = {
    "epistemic": ("Epistemic sampling", "#215D9C"),
    "expected-reduction": ("Expected variance reduction", "#0B7161"),
    "random": ("Random sampling", "#9A4A13"),
}


def save(fig, path):
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)
    print(path)


def plot_learning_curves(metrics, material, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.35), constrained_layout=True)
    fig.suptitle(f"{material} copper · Prediction error on held-out shots", fontsize=15, fontweight="bold")
    saved_policies = set(metrics["policy"])
    for ax, metric, label in zip(
        axes, ("holdout_rmse_gpa", "holdout_mae_gpa"), ("RMSE", "MAE")
    ):
        for policy, (name, color) in POLICIES.items():
            if policy not in saved_policies:
                continue
            by_round = metrics.loc[metrics["policy"].eq(policy)].groupby("round")[metric]
            mean = by_round.mean()
            x = mean.index.to_numpy()
            ax.fill_between(x, by_round.quantile(0.25), by_round.quantile(0.75), color=color, alpha=0.13)
            ax.plot(x, mean, color=color, lw=2, ls="--" if policy == "random" else "-", label=name)
        ax.set(xlabel="Completed queries after seed shots", ylabel=f"{label} (GPa)", ylim=(0, None))
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].legend(frameon=False, title="Mean across folds and repeats\nShading shows the middle 50%")
    save(fig, path)


def plot_query_history(history, features, title, color, path):
    fig, axes = plt.subplots(
        len(features) + 1, 1, figsize=(8.4, 2.0 * len(features) + 2.35),
        sharex=True, squeeze=False, constrained_layout=True
    )
    fig.suptitle(f"Queries during replay\n{title}", fontsize=14)
    for ax, feature in zip(axes[:, 0], features):
        ax.scatter(history["round"], history[feature], color=color, s=32, zorder=3)
        ax.set_ylabel(feature)
    ax = axes[-1, 0]
    ax.plot(history["round"], history["epistemic_std_gpa"], color=color, marker="o", ms=4, lw=1.6)
    ax.set(xlabel="Query number", ylabel="Epistemic SD before\nmeasurement (GPa)", ylim=(0, None))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, path)


def plot_gp_snapshots(history, seed_ids, holdout_settings, designs, outcomes, feature, title, color, path):
    seed_x = designs.loc[seed_ids, feature].to_numpy()
    seed_y = outcomes.loc[seed_ids].to_numpy()
    query_x = history[feature].to_numpy()
    query_y = history["revealed_spall_gpa"].to_numpy()
    all_x = designs[feature]
    grid = np.linspace(all_x.min(), all_x.max(), 301)
    n_queries = len(history)
    snapshots = sorted({0, n_queries // 2, n_queries})

    fig, axes = plt.subplots(1, len(snapshots), figsize=(4.2 * len(snapshots), 4.45), sharey=True)
    fig.subplots_adjust(left=0.082, right=0.98, bottom=0.24, top=0.76, wspace=0.14)
    fig.suptitle(f"Spall strength predictions during replay\n{title}", fontsize=14, y=0.97)
    fig.supxlabel(feature, y=0.13)
    axes[0].set_ylabel(TARGET)
    for ax, completed in zip(axes, snapshots):
        known_x = np.concatenate((seed_x, query_x[:completed]))
        known_y = np.concatenate((seed_y, query_y[:completed]))
        gp = LatentGP().fit(known_x[:, None], known_y)
        mean, std = gp.predict(grid[:, None])
        ax.fill_between(grid, mean - 1.96 * std, mean + 1.96 * std, color=color, alpha=0.15,
                        label="95% latent GP band")
        ax.plot(grid, mean, color=color, lw=2, label="GP mean")
        for setting in holdout_settings:
            ax.axvline(setting, ls=":", color="#63717A", lw=1.4, label="Held-out setting")
        ax.scatter(known_x, known_y, color="#213442", s=20, alpha=0.8, zorder=3, label="Revealed shots")
        if completed < n_queries:
            next_query = history.iloc[completed]
            ax.scatter(next_query[feature], next_query["predicted_spall_gpa"], color="#C16C0F",
                       marker="D", s=48, edgecolor="white", linewidth=0.8, zorder=4, label="Next query")
        step_title = "Seed only" if completed == 0 else f"After {completed} {'query' if completed == 1 else 'queries'}"
        ax.set_title(f"{step_title}  ·  {len(known_y)} shots", fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))

    handles, labels = axes[0].get_legend_handles_labels()
    legend = dict(zip(labels, handles))
    fig.legend(legend.values(), legend.keys(), loc="lower center", ncol=3, frameon=False, fontsize=9)
    save(fig, path)


def plot_run(args):
    run_dir = args.run_dir
    if not (run_dir / "run.json").is_file():
        raise ValueError(f"No saved replay at {run_dir}. Run python -m Active_learning.replay first.")
    run = json.loads((run_dir / "run.json").read_text())
    metrics = pd.read_csv(run_dir / "metrics.csv")
    selections = pd.read_csv(run_dir / "selections.csv", dtype={SHOT_ID: "string"})
    pair = selections["fold"].eq(args.fold) & selections["repeat"].eq(args.repeat)
    history = selections.loc[pair & selections["policy"].eq(args.policy)].sort_values("round")
    if history.empty:
        raise ValueError(f"No selections for fold {args.fold}, repeat {args.repeat}, policy {args.policy}.")

    features = run["features"]
    name, color = POLICIES[args.policy]
    title = f"{run['material']} copper · {name} · Fold {args.fold}, repeat {args.repeat}"
    suffix = f"fold{args.fold}_repeat{args.repeat}_{args.policy}.png"
    output_dir = args.output_dir or run_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curves(metrics, run["material"], output_dir / "learning_curves.png")
    plot_query_history(history, features, title, color, output_dir / f"query_history_{suffix}")

    if len(features) == 1:
        dataset = args.data or ROOT / run["dataset"]
        if not dataset.is_file():
            raise ValueError(f"GP snapshots require the original dataset. Supply its path with --data (missing {dataset}).")
        designs, outcomes, _, _ = load_pool(dataset, run["material"], features, run["group_column"])
        seeds = pd.read_csv(run_dir / "initial_shots.csv", dtype={SHOT_ID: "string"})
        seed_ids = seeds.loc[seeds["fold"].eq(args.fold) & seeds["repeat"].eq(args.repeat), SHOT_ID]
        holdout = pd.read_csv(run_dir / "holdout.csv")
        feature = features[0]
        held_out = holdout.loc[holdout["fold"].eq(args.fold), feature].unique()
        if seed_ids.empty:
            raise ValueError(f"No seed shots for fold {args.fold}, repeat {args.repeat}.")
        plot_gp_snapshots(history, seed_ids, held_out, designs, outcomes, feature, title, color,
                          output_dir / f"gp_snapshots_{suffix}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/active_learning")
    parser.add_argument("--output-dir", type=Path, help="Default: the run's plots/ directory")
    parser.add_argument("--data", type=Path, help="Override the original CSV path for GP snapshots")
    parser.add_argument("--fold", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--policy", choices=POLICIES, default="epistemic")
    args = parser.parse_args()

    try:
        with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                             "axes.grid": True, "grid.alpha": 0.18, "axes.axisbelow": True}):
            plot_run(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
