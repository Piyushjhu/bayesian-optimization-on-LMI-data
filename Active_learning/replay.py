"""Replay pool-based active learning against a fixed historical copper dataset."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from ML_operations.src.latent_gp import LatentGP

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Spall Strength (GPa)"
TARGET_ERROR = "Spall Strength Err (GPa)"
SHOT_ID = "Filename"
DEFAULT_POLICIES = ("epistemic", "random")
POLICIES = ("epistemic", "expected-reduction", "random")


def load_pool(path, material, feature_columns, group_column):
    if {TARGET, TARGET_ERROR}.intersection([*feature_columns, group_column]):
        raise ValueError("The response and its error column cannot be used as design inputs or groups.")
    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError("Each design input must be listed once.")

    frame = pd.read_csv(path, dtype={SHOT_ID: "string"})
    required = {SHOT_ID, "Material", TARGET, *feature_columns}
    if group_column:
        required.add(group_column)
    missing = required.difference(frame)
    if missing:
        raise ValueError(f"CSV is missing columns: {', '.join(sorted(missing))}")

    frame = frame.loc[frame["Material"].eq(material)].copy()
    numeric_columns = [*feature_columns, TARGET]
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    eligible = np.isfinite(numeric).all(axis=1)
    excluded = int((~eligible).sum())
    frame = frame.loc[eligible]
    ids = pd.Index(frame[SHOT_ID].str.strip(), name=SHOT_ID)
    if ids.hasnans or (ids == "").any() or not ids.is_unique:
        raise ValueError("Eligible shots must have nonempty, unique filenames.")
    designs = numeric.loc[eligible, feature_columns].set_axis(ids)
    outcomes = numeric.loc[eligible, TARGET].set_axis(ids)
    if group_column:
        values = frame[group_column].astype("string").str.strip()
        if values.isna().any() or values.eq("").any():
            raise ValueError("Every eligible shot must have a holdout group.")
        groups = pd.factorize(values)[0]
    else:
        groups = pd.factorize(pd.MultiIndex.from_frame(designs))[0]
    return designs, outcomes, groups, excluded


def replay_policy(designs, outcomes, initial_ids, pool_ids, holdout_ids, budget, seed, policy):
    if policy not in POLICIES:
        raise ValueError(f"Unknown replay policy: {policy}")
    observed = outcomes.loc[initial_ids].copy()
    available = pool_ids[~pool_ids.isin(initial_ids)]
    if policy == "expected-reduction":
        reference_designs = designs.loc[pool_ids].drop_duplicates().to_numpy()
    rng = np.random.default_rng(seed)
    metrics, selections = [], []

    for step in range(budget + 1):
        gp = LatentGP().fit(designs.loc[observed.index].to_numpy(), observed.to_numpy())
        holdout_mean, _ = gp.predict(designs.loc[holdout_ids].to_numpy())
        error = holdout_mean - outcomes.loc[holdout_ids].to_numpy()
        metrics.append({
            "round": step,
            "n_observed": len(observed),
            "holdout_rmse_gpa": float(np.sqrt(np.mean(error**2))),
            "holdout_mae_gpa": float(np.mean(np.abs(error))),
        })
        if step == budget:
            break

        # Only the available design inputs reach this selection step.
        candidates = designs.loc[available].to_numpy()
        means, epistemic_std = gp.predict(candidates)
        if policy == "random":
            selected = int(rng.integers(len(available)))
        else:
            score = epistemic_std
            if policy == "expected-reduction":
                score = gp.expected_variance_reduction(candidates, reference_designs)
            tied = np.flatnonzero(np.isclose(score, score.max(), rtol=1e-9, atol=1e-12))
            selected = int(rng.choice(tied))

        shot = available[selected]
        measured = float(outcomes.loc[shot])
        selection = {
            "round": step + 1,
            SHOT_ID: shot,
            **designs.loc[shot].to_dict(),
            "predicted_spall_gpa": float(means[selected]),
            "epistemic_std_gpa": float(epistemic_std[selected]),
            "revealed_spall_gpa": measured,
        }
        if policy == "expected-reduction":
            selection["expected_mean_variance_reduction_gpa2"] = float(score[selected])
        selections.append(selection)
        observed.loc[shot] = measured
        available = available.delete(selected)

    return metrics, selections


def run_replay(args):
    designs, outcomes, groups, excluded = load_pool(
        args.data, args.material, args.features, args.group_column
    )
    n_groups = np.unique(groups).size
    if n_groups < 2:
        raise ValueError("At least two distinct holdout groups are needed.")
    if args.test_fraction is None:
        splitter = GroupKFold(n_splits=min(5, n_groups))
    else:
        splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_fraction, random_state=args.seed)
    folds = list(splitter.split(designs, groups=groups))
    smallest_pool = min(len(pool) for pool, holdout in folds)
    if args.initial_size + args.query_budget > smallest_pool:
        raise ValueError(f"Initial size plus query budget exceeds the smallest pool of {smallest_pool} shots.")

    rng = np.random.default_rng(args.seed)
    policies = getattr(args, "policies", DEFAULT_POLICIES)
    all_metrics, all_selections, all_seeds, holdouts, fold_details = [], [], [], [], []
    for fold, (pool, holdout) in enumerate(folds, start=1):
        pool_ids, holdout_ids = designs.index[pool], designs.index[holdout]
        holdouts.append(designs.loc[holdout_ids].assign(fold=fold).reset_index())
        fold_details.append({
            "fold": fold,
            "pool_shots": len(pool_ids),
            "holdout_shots": len(holdout_ids),
            "holdout_groups": int(np.unique(groups[holdout]).size),
        })
        for repeat in range(1, args.repeats + 1):
            initial_ids = rng.choice(pool_ids, size=args.initial_size, replace=False)
            policy_seed = int(rng.integers(2**32))
            context = {"fold": fold, "repeat": repeat}
            all_seeds.extend({**context, SHOT_ID: shot} for shot in initial_ids)
            for policy in policies:
                metrics, selections = replay_policy(
                    designs, outcomes, initial_ids, pool_ids, holdout_ids,
                    args.query_budget, policy_seed, policy
                )
                all_metrics.extend({**context, "policy": policy, **row} for row in metrics)
                all_selections.extend({**context, "policy": policy, **row} for row in selections)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_metrics).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(all_selections).to_csv(args.output_dir / "selections.csv", index=False)
    pd.DataFrame(all_seeds).to_csv(args.output_dir / "initial_shots.csv", index=False)
    pd.concat(holdouts, ignore_index=True).to_csv(args.output_dir / "holdout.csv", index=False)
    split = {
        "dataset": str(args.data),
        "material": args.material,
        "features": args.features,
        "group_column": args.group_column,
        "seed": args.seed,
        "initial_size": args.initial_size,
        "query_budget": args.query_budget,
        "repeats": args.repeats,
        "policies": list(policies),
        "requested_test_fraction": args.test_fraction,
        "eligible_shots": len(designs),
        "excluded_shots": excluded,
        "groups": int(n_groups),
        "folds": fold_details,
    }
    (args.output_dir / "run.json").write_text(json.dumps(split, indent=2) + "\n")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/copper_spall_sep2025.csv")
    parser.add_argument("--material", default="Poly")
    parser.add_argument("--features", nargs="+", default=["Energy (mJ)"], metavar="COLUMN")
    parser.add_argument("--group-column", help="Optional specimen or batch ID for the holdout split")
    parser.add_argument("--initial-size", type=int, default=6)
    parser.add_argument("--query-budget", type=int, default=15)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=DEFAULT_POLICIES,
                        help="Policies to compare on the same seeds and holdouts (default: epistemic random)")
    parser.add_argument("--test-fraction", type=float, help="Use one random grouped holdout instead of grouped folds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, help="Defaults to a separate directory for expected reduction")
    args = parser.parse_args()
    if args.initial_size < 2 or args.query_budget < 1 or args.repeats < 1:
        parser.error("Use at least 2 initial shots, 1 query, and 1 repeat.")
    if args.test_fraction is not None and not 0 < args.test_fraction < 1:
        parser.error("--test-fraction must be between 0 and 1.")
    if len(args.policies) != len(set(args.policies)):
        parser.error("List each policy at most once.")
    if args.output_dir is None:
        run_name = "active_learning_expected_reduction" if "expected-reduction" in args.policies else "active_learning"
        args.output_dir = ROOT / "runs" / run_name

    try:
        split = run_replay(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{split['eligible_shots']} eligible shots across {split['groups']} groups and {len(split['folds'])} holdout folds")
    print(f"Replay results: {args.output_dir}")


if __name__ == "__main__":
    main()
