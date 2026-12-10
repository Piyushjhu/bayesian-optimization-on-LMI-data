# LMI Autonomy Work

This project compares ways to choose experiments for laser-driven micro-flyer impact (LMI). Start with a synthetic function to see how Bayesian optimization (BO) selects points. Then run the HELIX-inspired simulator to study spall strength versus achieved shock stress. Both tutorials generate their observations locally.

## Set up Python

Use Python 3.10 or newer. The pinned environment was verified with Python 3.13 on Apple silicon. Run the following commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m pip check
```

For the pinned environment, install `requirements-lock.txt` and then use `python -m pip install --no-deps -e .`. In VS Code, select `.venv/bin/python` with **Python: Select Interpreter**.

## Run the tutorials

1. **BO versus Latin hypercube.** Both methods start with the same four observations. BO picks each follow-up using expected improvement. Latin hypercube uses a preplanned, space-filling schedule.

   ```sh
   python -m Toy_problems.bo_lhs_comparison
   ```

   Open `runs/bo_lhs_tutorial/comparison.png`. The [tutorial](docs/toy_tutorial_notes.md) explains the four panels and how to change the shot budget or noise.

2. **Sampling the HELIX twin.** Request shock stress, simulate the shot at the corresponding waveplate angle, and learn from achieved stress. The comparison includes BO, Latin hypercube, and active learning.

   ```sh
   python -m Toy_problems.lmi_stress_comparison
   ```

   Open `sampling_comparison.png` and `stress_response.png` in `runs/lmi_stress_policy_comparison/`. The [HELIX toy guide](Toy_problems/README.md#lmi-digital-twin-and-active-learning) explains the shot summaries, missing spall values, and uncertainty.

## Repository guide

- [Toy problems](Toy_problems/README.md) contains the synthetic examples and earlier GP demos.
- [Active learning](Active_learning/README.md) contains offline replay tools for users who supply their own HELIX or copper-spall data.
- [Cu–Ti optimization](CuTi_optimization/README.md) provides empty input templates and a multi-objective ranking workflow.
- [ML operations](docs/modular_workflow.md) covers the reusable preprocessing, GP, BO, and plotting modules. [Spall analysis](Spall_analysis/) contains the earlier research scripts.

## Local research files

Keep measurements in `data/` or `CuTi_optimization/data/`. See the [input guide](data/README.md) for filenames and schemas. Data files, slides, historical figure snapshots, and generated runs are ignored by Git. The tutorials build fresh figures from the included code. Use `git add --dry-run -A` to review what a commit would pick up.
