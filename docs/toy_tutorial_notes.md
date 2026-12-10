# Bayesian optimization versus Latin hypercube

We want to find the maximum of a function using a small number of noisy observations. In the toy, the input is a number `x` between 0 and 2. Each observation returns

```text
observed_y = sin(3x) + 0.3 cos(9x) + 0.5x + measurement_noise
```

The toy knows the underlying function. We use it to score the designs after taking the shots. BO makes its requests using only the observations collected so far.

## Run the comparison

From the repository root with Python set up, run the module and open `runs/bo_lhs_tutorial/comparison.png`.

```sh
python -m Toy_problems.bo_lhs_comparison
```

The default runs 20 paired repeats with 12 attempted shots per method. Each pair uses the same four initial shots and the same sequence of measurement noise. Try a shorter run or change the noise with these options.

```sh
python -m Toy_problems.bo_lhs_comparison --repeats 3 --shot-budget 10 --noise-sd 0.1 --output-dir runs/noisier_toy
```

## How the two shot lists are made

1. **Latin hypercube sampling.** Divide the input range into equal-width intervals. Pick one point per interval from the common candidate grid, then shuffle the shot order. The full schedule is set before any measurement.
2. **Bayesian optimization.** Start with the first four points from that same schedule. After each measurement, fit a Gaussian process (GP) to the collected points. It estimates the response and the remaining uncertainty at every candidate. For each unused candidate, compute the expected amount by which its underlying response could exceed the best observed value. The candidate with the largest **expected improvement** is the next shot.

Both methods fit the same GP. Latin hypercube uses its GP to evaluate the sampled data, and BO also uses the GP to select follow-up shots.

## Read the figure

- **Top row.** Each panel shows the first paired run. Dots are noisy observations, the dashed line is the underlying function, and the solid line and band describe the final GP's prediction and epistemic uncertainty.
- **Bottom left.** The gap to the true peak is the largest true response on the candidate grid minus the highest true response at a point the method has sampled. A gap of zero means a shot reached that grid's maximum.
- **Bottom right.** RMSE measures how closely the GP mean matches the known function on a separate evaluation grid. It measures the quality of the entire map.

The bottom lines are medians across repeats, with the middle half of results shaded. An experiment near the maximum can improve the peak search while leaving large gaps in the map. Use the plot to see what happens at your chosen budget and noise level. The output folder also contains `shots.csv`, `metrics.csv`, and `run.json`.

## Try the HELIX twin next

The [HELIX toy](../Toy_problems/README.md#lmi-digital-twin-and-active-learning) replaces the function with an offline shock experiment. It links a requested stress to a waveplate angle and returns the achieved stress and tensile strain rate, with spall strength when the toy predicts a usable pullback. Its comparison adds active learning, which uses the estimated gain in map precision to pick the next setting.

The earlier [simple-versus-enhanced BO example](../Toy_problems/README.md#simple-vs-enhanced-bayesian-optimization) includes per-iteration expected-improvement plots for the same synthetic function.
