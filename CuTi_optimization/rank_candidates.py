"""Rank feasible Cu–Ti experiments by two-objective expected hypervolume improvement."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from ML_operations.src.latent_gp import LatentGP

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "CuTi_optimization/data"
OBJECTIVES = ("spall_gpa", "hel_gpa")
BASIS = ("at_pct", "wt_pct")


def numeric(frame, column, *, allow_missing=False):
    raw = frame[column]
    values = pd.to_numeric(raw, errors="coerce")
    invalid = ~np.isfinite(values)
    if allow_missing:
        invalid &= raw.notna()
    if invalid.any():
        raise ValueError(f"{column} contains invalid or missing numeric values.")
    return values


def read_slice(path, id_column, features, ti, basis, tolerance, *, measured):
    if not path.is_file():
        raise ValueError(f"Supply {path} using the headers in CuTi_optimization/templates/.")

    frame = pd.read_csv(path, dtype={id_column: "string"})
    required = {id_column, "ti_pct", "ti_basis", *features}
    if measured:
        required.update(OBJECTIVES)
    missing = required.difference(frame)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")

    ids = frame[id_column].str.strip()
    if ids.isna().any() or ids.eq("").any() or not ids.is_unique:
        raise ValueError(f"{path.name} requires nonempty, unique {id_column} values.")
    frame[id_column] = ids
    compositions = numeric(frame, "ti_pct")
    if not compositions.between(0, 100).all() or not frame["ti_basis"].isin(BASIS).all():
        raise ValueError(f"{path.name} requires Ti percentages in [0, 100] and basis at_pct or wt_pct.")

    selected = frame.loc[
        frame["ti_basis"].eq(basis) & np.isclose(compositions, ti, atol=tolerance, rtol=0)
    ].copy()
    if selected.empty:
        raise ValueError(f"{path.name} has no rows matching {ti:g} {basis} Ti (±{tolerance:g}).")

    selected["ti_pct"] = compositions.loc[selected.index]
    for column in features:
        selected[column] = numeric(selected, column)
    return selected


def pareto_front(points):
    """Return unique nondominated pairs, sorted by increasing first objective."""
    points = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    kept = []
    best_second = -np.inf
    for point in points[::-1]:
        if point[1] > best_second:
            kept.append(point)
            best_second = point[1]
    return np.asarray(kept[::-1]).reshape(-1, 2)


def expected_excess(mean, std, threshold):
    delta = mean - threshold
    positive_std = std > 0
    z = np.divide(delta, std, out=np.zeros_like(delta), where=positive_std)
    density = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(positive_std, delta * ndtr(z) + std * density, np.maximum(delta, 0))


def expected_hypervolume_improvement(means, stds, baseline, reference):
    """Analytic single-candidate EHVI for two independent normal predictions."""
    front = pareto_front(baseline[(baseline > reference).all(axis=1)])
    lower = reference[0]
    improvement = np.zeros(len(means))
    for upper, height in front:
        width = (
            expected_excess(means[:, 0], stds[:, 0], lower)
            - expected_excess(means[:, 0], stds[:, 0], upper)
        )
        improvement += width * expected_excess(means[:, 1], stds[:, 1], height)
        lower = upper
    improvement += (
        expected_excess(means[:, 0], stds[:, 0], lower)
        * expected_excess(means[:, 1], stds[:, 1], reference[1])
    )
    return np.maximum(improvement, 0.0)


def rank(args):
    experiments = read_slice(
        args.experiments, "experiment_id", args.features, args.ti, args.ti_basis,
        args.ti_tolerance, measured=True
    )
    candidates = read_slice(
        args.candidates, "candidate_id", args.features, args.ti, args.ti_basis,
        args.ti_tolerance, measured=False
    )
    predictions = candidates[["candidate_id", "ti_pct", "ti_basis", *args.features]].copy()
    means, stds, suggested_reference, counts = [], [], [], {}
    for objective in OBJECTIVES:
        experiments[objective] = numeric(experiments, objective, allow_missing=True)
        measured = experiments.loc[experiments[objective].notna()]
        if len(measured[args.features].drop_duplicates()) < 2:
            raise ValueError(f"{objective} needs observations at two or more distinct conditions.")

        std_column = objective.replace("_gpa", "_std_gpa")
        measurement_std = None
        if std_column in measured:
            measurement_std = numeric(measured, std_column, allow_missing=True).fillna(0).to_numpy()
            if (measurement_std < 0).any():
                raise ValueError(f"{std_column} cannot be negative.")

        values = measured[objective].to_numpy()
        gp = LatentGP().fit(measured[args.features].to_numpy(), values, measurement_std)
        mean, std = gp.predict(candidates[args.features].to_numpy())
        key = objective.removesuffix("_gpa")
        predictions[f"predicted_{objective}"] = mean
        predictions[f"{key}_epistemic_std_gpa"] = std
        means.append(mean)
        stds.append(std)
        suggested_reference.append(float(values.min() - max(0.1 * np.ptp(values), 0.01)))
        counts[objective] = len(measured)

    # Replicates are averaged for the observed front, including objectives
    # measured on separate shots at exactly the same numeric design settings.
    grouped = experiments.groupby(args.features, as_index=False)[list(OBJECTIVES)].mean()
    paired = grouped.dropna(subset=list(OBJECTIVES))
    observed = paired[list(OBJECTIVES)].to_numpy()
    front = pareto_front(observed)
    front_rows = paired.merge(pd.DataFrame(front, columns=OBJECTIVES), on=list(OBJECTIVES))
    reference = np.asarray(args.reference_point if args.reference_point else suggested_reference)
    predictions["ehvi_gpa2"] = expected_hypervolume_improvement(
        np.column_stack(means), np.column_stack(stds), front, reference
    )
    predictions = predictions.sort_values(["ehvi_gpa2", "candidate_id"], ascending=[False, True])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output_dir / "ranked_candidates.csv", index=False)
    front_rows.sort_values(list(OBJECTIVES)).to_csv(args.output_dir / "observed_pareto_front.csv", index=False)
    summary = {
        "target_ti_pct": args.ti,
        "ti_basis": args.ti_basis,
        "ti_tolerance": args.ti_tolerance,
        "design_features": args.features,
        "measurements_by_objective": counts,
        "paired_designs": len(paired),
        "candidates": len(candidates),
        "reference_point_gpa": dict(zip(OBJECTIVES, reference.tolist())),
    }
    (args.output_dir / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ti", type=float, required=True, help="Fixed Ti percentage in the selected basis")
    parser.add_argument("--ti-basis", choices=BASIS, required=True)
    parser.add_argument("--ti-tolerance", type=float, default=0, help="Allowed composition window in percentage points")
    parser.add_argument("--features", nargs="+", required=True, metavar="COLUMN", help="Numeric controllable design columns")
    parser.add_argument("--experiments", type=Path, default=DATA_DIR / "experiments.csv")
    parser.add_argument("--candidates", type=Path, default=DATA_DIR / "candidates.csv")
    parser.add_argument("--reference-point", nargs=2, type=float, metavar=("SPALL", "HEL"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/cuti_optimization")
    args = parser.parse_args()

    reserved = {"experiment_id", "candidate_id", "condition_id", "ti_pct", "ti_basis", *OBJECTIVES,
                "spall_std_gpa", "hel_std_gpa"}
    if reserved.intersection(args.features) or len(set(args.features)) != len(args.features):
        parser.error("Use unique design columns, excluding IDs, composition, outcomes and measurement errors.")
    if not 0 <= args.ti <= 100 or not np.isfinite(args.ti_tolerance) or args.ti_tolerance < 0:
        parser.error("Use Ti in [0, 100] and a finite, nonnegative composition tolerance.")
    if args.reference_point and not np.isfinite(args.reference_point).all():
        parser.error("The reference point must be finite.")

    try:
        predictions = rank(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Ranked {len(predictions)} candidates at {args.ti:g} {args.ti_basis} Ti.")
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
