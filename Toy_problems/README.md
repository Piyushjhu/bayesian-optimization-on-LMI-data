# Toy problems

Run these examples from the project root after [setting up Python](../README.md#set-up-python). Each generates its observations locally.

## Start with BO versus Latin hypercube

```sh
.venv/bin/python -m Toy_problems.bo_lhs_comparison
```

Open `runs/bo_lhs_tutorial/comparison.png` to compare how the designs find the peak of a noisy one-dimensional function and how well their GPs map the full curve. The [guided tutorial](../docs/toy_tutorial_notes.md) explains the setup, shot lists, and figure.

## LMI digital twin and active learning

The toy uses a fixed **100 µm Al flyer** and **0.508 mm C110-H02 copper target**. To map spall strength versus peak shock stress, start with the stress-directed loop.

```sh
.venv/bin/python -m Toy_problems.lmi_stress_learning
```

The learner requests a stress in GPa. The controller inverts Al–Cu impedance matching for the required flyer speed and inverts the median HELIX launch calibration for the angle. The twin simulates that shot and returns a HELIX-style summary. The learner fits spall strength against the **reported peak shock stress** from each usable shot. The requested stress, commanded angle, reported stress, spall strength, tensile strain rate, and measurement uncertainties all stay in the shot log. The GP uses the reported strength SD and treats the reported stress as a point estimate.

The default policy averages the expected benefit of a shot over plausible achieved stresses drawn from the launch calibration and the toy's diagnostic scatter. At each possible stress, it multiplies the estimated probability of returning usable spall by the expected drop in mean GP variance across the stress grid. The loop starts with five requests and allows 15 further requests by default. Requests may repeat. It stops on the uncertainty tolerance when usable results bracket the requested range, or at the shot budget. Use `--stress-range MIN_GPA MAX_GPA` to focus within the nominal calibration or `--policy epistemic` to compare with maximum local uncertainty.

The default run writes `active_learning.png`, `shots.csv`, `metrics.csv`, `predictions.csv`, and `run.json` under `runs/lmi_stress_learning/`. The plot shows the spall map, the difference between requested and achieved stress, and the uncertainty history. The nominal reference used for RMSE comes from the twin after the run and is defined only where the twin returns nominal spall. The `run_shot` callback supplies simulated summaries in this workflow. A HELIX integration would supply summaries from PDV processing through that same interface. [Stress-directed learner](lmi_stress_learning.py) · [Stress-to-angle controller](lmi_stress_control.py)

### Compare BO, active learning, and Latin hypercube sampling

```sh
.venv/bin/python -m Toy_problems.lmi_stress_comparison
```

All three methods request shock stresses on the same grid and use the same 100 µm Al flyer and 508 µm Cu twin. BO and active learning share five equally spaced seed requests. BO chooses follow-ups based on the expected gain over the best reported strength. Active learning chooses follow-ups based on their expected reduction in uncertainty across the map. Both discount requests that are unlikely to return usable strength and average over launch scatter. Latin hypercube preplans its entire list by choosing one grid setting per equal-width stress stratum and shuffling the order.

The default uses 20 matched repeats at 20 attempted shots per design. A repeat shares the sequence of launch quantiles and velocity perturbations across methods. Shots with blank strength count toward the budget.

Open these figures in `runs/lmi_stress_policy_comparison/`.

- `stress_response.png` shows strength and tensile strain rate versus **achieved** shock stress for the first repeat. A shot can have a rate even when its strength is blank.
- `sampling_comparison.png` shows prediction error and uncertainty-band coverage on a common nominal stress grid, the count of usable spall strengths, and the highest reported spall strength found. Peak search uses the reported value with simulated noise. Lines show medians, with the middle half of repeat results shaded. Each GP fits to achieved stress and usable strength. Error and coverage use runs with at least two usable strengths at that budget and are evaluated where the nominal twin yields spall.

The folder includes the shot history, metrics, and run settings. Use `--stress-range MIN_GPA MAX_GPA`, `--query-budget`, `--repeats`, and `--output-dir` to change the comparison.

### Explore shock stress and tensile strain rate

For offline geometry studies, pass a Cu target thickness to the twin while keeping the 100 µm Al flyer. At a fixed nominal stress, the controller uses the same waveplate angle across gauges. In the toy, the thickness changes the release timing and hence the tensile strain rate inferred from the pullback. These estimates use the same one-dimensional release approximation as the default twin. The synthetic spall law still depends on shock stress alone.

```python
from numpy.random import default_rng
from Toy_problems.lmi_digital_twin import simulate_shot
from Toy_problems.lmi_stress_control import nominal_stress_rate_settings, plan_stress_rate_shot

# Illustrative offline gauges, in micrometers.
gauges = [457.2, 508.0, 558.8]
settings = nominal_stress_rate_settings(4.0, gauges)
for setting in settings:
    print(setting.target_thickness_um, setting.nominal_strain_rate_s1, setting.nominal_spall_resolved)

plan = plan_stress_rate_shot(
    4.0, 1.24e6, target_thicknesses_um=gauges, strain_rate_tolerance_s1=0.02e6
)
shot = simulate_shot(
    plan.stress_command.angle_deg, default_rng(123),
    target_thickness_um=plan.target_thickness_um,
)
```

The planner considers supplied gauges with a nominal pullback slope and requires the nearest nominal rate to fall within the caller's tolerance. It reports nominal spall availability separately. The simulated achieved rate and spall availability can vary with launch scatter and diagnostic error. Physical planning requires available target gauges and a validated reachability map.

### Angle-based examples

These examples use the waveplate angle as the GP input over the 30°–40° calibration range.

```sh
.venv/bin/python -m Toy_problems.lmi_active_learning
.venv/bin/python -m Toy_problems.lmi_active_learning --policy expected-reduction
.venv/bin/python -m Toy_problems.lmi_active_learning --target stress --output-dir runs/lmi_twin_stress
```

Open `active_learning.png` in `runs/lmi_twin/` for the default policy or `runs/lmi_twin_expected_reduction/` for expected reduction. The run also writes `shots.csv`, `metrics.csv`, `predictions.csv`, and `run.json`. Select `--target spall`, `stress`, or `strain`, and use `--tolerance` to set the maximum epistemic standard deviation in that target's units. The learner takes five seed shots and requests up to 15 new shots by default, using a 41-point angle grid. It checks uncertainty after each round and keeps missing responses visible. When requests return missing labels, a small GP uncertainty alone cannot terminate the run as a complete map. Use `--angle-range MIN MAX` to query a narrower region within the calibration.

The default `epistemic` policy queries the available angle with the largest GP standard deviation. With `--policy expected-reduction`, the query score is the **chance of getting a usable label times the expected drop in mean latent variance across the angle grid if the shot is usable**. The chance is a Gaussian-weighted fraction of usable shots seen so far, with one prior shot split equally between usable and missing. The weighting length is one quarter of the angle range, the spacing of the five seed shots. Candidate measurement SD is approximated by the median of the reported SDs so far. Each shot has equal cost. The GP updates after each usable return, and every return updates the estimated probability.

Run the first two commands with the same seed and budget to compare the policies. Look at `valid_labels`, `max_epistemic_sd`, and `nominal_rmse` in `metrics.csv`. The RMSE compares predictions with the nominal twin at angles where it returns a label. It is calculated after the run, and the nominal curve is also used in the plot. For expected reduction, `predictions.csv` logs the label probability, expected mean variance reduction, and candidate availability at each round.

### Calibration and physics

- [The twin](lmi_digital_twin.py) linearly interpolates nominal delivered energy between the digitized Fig. 4(a) points at 30°, 33°, 35°, and 40°. It samples a flyer-speed quantile from the discernible aluminum markers in Fig. 13 and interpolates the same quantile between neighboring angle settings. This preserves bounded repeat scatter. These estimates come from plot markers, and some markers overlap. [HELIX calibration paper](https://doi.org/10.1007/s40192-026-00482-1)
- [The physics module](lmi_shot_physics.py) uses the HELIX v2 material coefficients and planar impedance matching for the initial compressive state. It applies the HELIX constant-speed release-fan approximation to estimate the target shock arrival and earliest/latest release overlap. The target free-surface plateau is idealized as twice the interface particle velocity. The HELIX-style reported peak stress is calculated from the simulated plateau.
- One descending pullback gives both tensile strain rate and spall strength. The drop is limited to half the nominal plateau velocity in this toy, and its duration stays inside the release-overlap window. An illustrative copper strength curve determines whether the available drop is sufficient to produce spall. The curve and drop fraction are synthetic assumptions. A shot without spall contributes a missing strength label and can still report a tensile rate.
- A shared, bounded velocity-scale perturbation with a synthetic 2% standard deviation gives correlated measurement errors. The GP receives the appropriate reported measurement standard deviation with each valid label. Shot-to-shot flyer scatter and the GP's epistemic uncertainty remain distinct quantities.

### Shot-summary fields

- Peak compressive shock stress (GPa) uses `Peak_Shock_Stress_GPa_Final` and `Peak_Shock_Stress_Uncertainty_GPa_Final`.
- Tensile strain rate (s⁻¹) uses `Strain_Rate_s1_Final` and `Strain_Rate_Uncertainty_s1_Final`.
- Spall strength (GPa) uses `Spall_Strength_GPa_Final` and `Spall_Strength_Uncertainty_GPa_Final`.

The summary also stores the commanded angle, nominal energy, sampled flyer velocity, release timing, and pullback geometry. Only the selected response and its uncertainty enter the GP. The nominal synthetic response is evaluated separately for the plot. Plots display the fitted property where that nominal response is defined, while the CSV retains the acquisition scores on the full requested grid.

## Simple vs. enhanced Bayesian optimization

```sh
MPLBACKEND=Agg python Toy_problems/bo_gp_tutorial_simple.py
```

The observations come from a synthetic one-dimensional function with noise. The tutorial compares a single RBF Gaussian process using expected improvement against an enhanced model with ensemble acquisition. It saves new plots in `runs/toy_tutorial/`.


## Modular examples

```sh
python -m Toy_problems.bo_tutorial
python -m Toy_problems.test_example_problem
```

The first command compares kernel and acquisition choices using the reusable `ML_operations` model and writes new plots and best-observed curves to `runs/toy_modular/`. The second builds a synthetic spall dataset to exercise preprocessing, kernel selection, batch suggestions, and uncertainty estimates.

`simple_test.py` and `test_enhanced_bo.py` contain smaller Gaussian-process and ensemble demonstrations. `bo_demo_simple.py` is a text walkthrough of the original experiment-design flow.
