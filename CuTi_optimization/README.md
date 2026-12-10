# Fixed-composition Cu–Ti Bayesian optimization

This study prepares a multi-objective BO workflow for maximizing spall strength and the Hugoniot elastic limit (HEL) at a specified Ti composition. The variables being optimized are the controllable conditions that can vary at that composition. The two objectives remain separate so the Pareto front can show their trade-offs. [Multi-objective BO with expected hypervolume improvement](https://papers.nips.cc/paper_files/paper/2020/file/6fec24eac8f18ed793f5eaad3dd7977c-Paper.pdf)

## When the data arrive

- Copy [the measurements template](templates/experiments.csv) to `data/experiments.csv` and enter one row per measured shot. Use a unique `experiment_id`. Use `condition_id` if there is a shared identifier for nominally identical conditions.
- Copy [the candidates template](templates/candidates.csv) to `data/candidates.csv` and enter one row per feasible, proposed condition with a unique `candidate_id`. Include the same numeric design columns as in the measured data. Replace `process_variable` with the actual control variable names when available.
- Enter the Ti percentage in `ti_pct` and specify `at_pct` or `wt_pct` in `ti_basis`. The workflow uses the chosen basis without unit conversion. It defaults to exact nominal composition matching. `--ti-tolerance` optionally matches within a specified number of percentage points.
- Report strengths in GPa. A shot can have one or both results, and a missing result should be blank. The optional `spall_std_gpa` and `hel_std_gpa` columns hold reported measurement standard deviations. A blank uncertainty leaves the GP's fitted residual noise as the available noise estimate for that record.

From the repository root, supply your actual composition, basis, and variable names:

```sh
python -m CuTi_optimization.rank_candidates \
  --ti "$TI_PCT" --ti-basis "$TI_BASIS" --features process_variable
```

Each GP requires measured values at two distinct design settings within the selected composition. Use numeric features available before running a candidate. If there are distinct categorical treatment families, the current numeric workflow can be run on separate CSV pairs for those families.

## Outputs and model

The ranking uses two independent GPs and single-candidate expected hypervolume improvement (EHVI). The observed Pareto front uses the mean measured objectives at each identical numeric setting, including when the two outcomes were measured on separate shots at that setting. Each GP trains on all available measurements for its objective. If no setting has both results, the observed front is empty and the first ranking measures expected gain from the reference point. The default reference is below each objective's minimum observed value. Use `--reference-point SPALL HEL` to hold a common reference across successive runs.

The files `ranked_candidates.csv`, `observed_pareto_front.csv`, and `run.json` go to `runs/cuti_optimization/`. The first ranking is for a single next experiment using a plug-in observed front. The implementation assumes independent objective posteriors and has been tested with synthetic inputs. It will need a review of units, feasible controls, and measurement grouping once the Cu–Ti data arrive.
