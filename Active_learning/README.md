# Closed-loop Gaussian process active learning

An instrument or simulator supplies measurements and their metadata, including the input settings. A Gaussian process fitted to the available data estimates the underlying property and its epistemic uncertainty at each feasible setting. The default learner requests a measurement where the latent posterior standard deviation is largest. When the result returns, the learner adds it to the dataset and refits the model. This acquisition rule is called **maximum-variance uncertainty sampling**. If the instrument automatically executes the requests and returns the results, the full loop is **autonomous experimentation**. [Gaussian process-driven autonomous experimentation](https://arxiv.org/abs/2006.02489)

For a prospective loop, define the parameter region to map and an uncertainty tolerance in the property's units. Stop when the largest latent posterior standard deviation across that region is at or below the tolerance. With a finite evaluation grid, the check applies to the grid points. If the measurement budget is reached first, report the remaining uncertainty. The stopping rule measures model-reported uncertainty. Held-out measurements can assess prediction error and uncertainty calibration. [Gaussian Processes for Machine Learning, Chapter 2](https://gaussianprocess.org/gpml/chapters/RW2.pdf)

To study spall strength versus achieved shock stress in a prospective loop, start with the HELIX twin. It translates a requested shock stress into a waveplate command and fits the GP to the stress reported by the shot. [Stress-directed HELIX twin](../Toy_problems/README.md#lmi-digital-twin-and-active-learning)

## HELIX archive replay

```sh
.venv/bin/python -m Active_learning.helix_replay
```

Supply a local [HELIX shot-summary CSV](../data/README.md#helix-htc2) before running this example. The replay selects the 100 µm Al and 500 µm Cu geometry and holds out one Cu specimen at a time. Acquired shots with blank strengths or missing processing consume the same budget as other acquired shots. The GP fits spall strength against **measured peak shock stress** using the reported strength uncertainty as a measurement SD.

All three designs share one initial shot at each of the four archived waveplate angles. Within each angle they use the same shuffled sequence of shots from the training specimen. The discrete Latin hypercube schedule preplans one shot per angle in each block, using the angles with shots remaining. Active learning chooses an angle to reduce the GP's mean variance over a stress grid spanning the shared initial results. BO chooses an angle using expected improvement in maximum strength. The adaptive designs estimate achieved stress from the peak stresses already revealed at each angle and discount their acquisition scores by the estimated chance of a usable label at that angle. Held-out shots only contribute to scoring. The four angles are the recorded HTC2 settings and require no extrapolation of the toy launch calibration.

Open `runs/helix_archive_comparison/sampling_comparison.png` for RMSE on detector-accepted strengths from the held-out specimen, usable-strength counts, coverage of held-out measurements by 95% prediction intervals, and the highest measured strength found in the replay. The ribbons show the middle half of the repeats across holdouts. Prediction intervals include estimated residual and reported measurement noise. Error and coverage are reported from the first fit with at least two usable strengths. Open `stress_response.png` for spall strength and tensile strain rate versus achieved peak shock stress. Use `--shot-budget`, `--repeats`, and `--output-dir` to change the replay.

## Copper-spall replay

This is pool-based uncertainty sampling for regression, evaluated by offline replay. The historical shots form a finite candidate pool. At each round the acquisition function sees configured design inputs, predicts an epistemic uncertainty for each available shot, and selects one. The replay then reveals that shot's recorded spall strength and refits the model. The current replay runs for a fixed query budget. [Pool-based active learning](https://minds.wisc.edu/items/37538f44-36ae-413e-8967-e6c831e17a8e)

The `epistemic` policy scores a candidate by the latent GP standard deviation at its setting. The optional `expected-reduction` policy estimates how much a shot at that setting would reduce the **mean latent variance across all distinct design settings in the training pool**. It uses the GP's covariance across settings and discounts noisy measurements. It fixes the fitted kernel parameters for this calculation and refits the model after each real reveal. The training pool supplies the reference settings. Held-out settings are used to evaluate prediction error. The replay is limited to archived shots with known spall labels, so its expected reduction assumes a usable return. The [HELIX twin](../Toy_problems/README.md#lmi-digital-twin-and-active-learning) also estimates the chance of a missing label. [Active Learning with Statistical Models](https://www.cs.cmu.edu/afs/cs/project/jair/pub/volume4/cohn96a-html/statmodels.html)

## Run

From the repository root, after installing the root `requirements.txt`:

```sh
python -m Active_learning.replay
python -m Active_learning.replay --material Nano --output-dir runs/active_learning_nano
.venv/bin/python -m Active_learning.replay --policies epistemic expected-reduction random
```

The default uses the September data, Poly shots, and the historical `Energy (mJ)` bin as the design input. The energy values match the dataset's bin labels. For prospective use, confirm the input corresponds to the experiment's planned setpoint. Use `--features` to choose numeric variables known before a shot. Measured shock stress and tensile strain rate would require pre-shot targets or a separate predictive mapping before they could guide a prospective query.

By default the replay samples six initial shots and reveals one outcome per round for 15 rounds. It runs five paired repeats per holdout fold. Epistemic sampling and uniform random sampling start from the same initial shots and are evaluated on the same holdout. Up to five group folds keep whole settings together. For a dataset with shared specimens or batches, `--group-column` can use that ID as the grouping unit instead. A held-out group is never eligible for selection in its fold. The replay skips shots with unavailable features or spall outcomes.

## Plot the saved replay

From the project root, run the plotter with the project's Python environment.

```sh
.venv/bin/python -m Active_learning.plot_replay
.venv/bin/python -m Active_learning.plot_replay --run-dir runs/active_learning_expected_reduction --policy expected-reduction
```

This command reads the existing replay results and saves PNGs under `runs/active_learning/plots/`. If you need to generate the replay first, run `.venv/bin/python -m Active_learning.replay`.

- `learning_curves.png` compares held-out RMSE and MAE for the saved policies. Lines show the mean across folds and repeats. Shading shows the middle half of those results.
- `query_history_*.png` shows the settings picked each round and the epistemic standard deviation at each setting just before its result was revealed.
- `gp_snapshots_*.png` shows the seed, midpoint, and final GP fits for a replay with one input. It uses seed shots and the recorded query outcomes to reconstruct each fit. The band is for the underlying GP response. Diamonds mark the next query at the model's predicted response, and dotted lines mark held-out settings.

The history and snapshots default to the epistemic policy, fold 1, repeat 1. Select another run with `--run-dir` and use `--fold`, `--repeat`, or `--policy random` to inspect another trajectory. If the original CSV has moved, use `--data /path/to/dataset.csv` to reconstruct the GP fits.

## Outputs

- `selections.csv` gives the selected shot, design settings, GP prediction and latent standard deviation before selection, and the outcome revealed afterward. Expected-reduction queries also record the estimated drop in mean variance in GPa².
- `metrics.csv` gives holdout MAE and RMSE in GPa at each measurement budget for each policy.
- `initial_shots.csv`, `holdout.csv`, and `run.json` record the split and run settings.

Poly has four usable energy bins. The default run holds each one out in turn. Use `--test-fraction` for a single randomly selected grouped holdout. A replay can assess queries only at settings represented by historical shots.
