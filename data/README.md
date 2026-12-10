# Local datasets

Place your own research data in this directory. Git ignores its contents apart from this guide. The [synthetic tutorials](../Toy_problems/README.md) can run immediately from a fresh checkout.

## HELIX HTC2

The [HELIX archive replay](../Active_learning/README.md#helix-archive-replay) expects `helix_htc2_al100_cu.csv` here by default. You can pass another path with `--data`. Use a HELIX merged shot summary that records the following fields.

- IDs and geometry in `PDV_FileName`, `Sample_ID`, `Sample material`, `Flyer_material`, `Flyer_Thickness (um)`, and `Target_Thickness_um`.
- Recorded control input in `Waveplate_Angle (Degrees)`.
- Measured values in `Peak_Shock_Stress_GPa`, `Spall_Strength_GPa`, `Spall_Strength_Unc_GPa`, and `Spall_StrainRate_s^-1`.
- Detector acceptance in `Spall_OK`. Rows whose acquired filename is present consume replay budget even when strength or peak stress is unavailable.

The replay selects the 100 µm Al flyer and 500 µm Cu target cohort and holds out one specimen at a time.

## Copper-spall workflows

`Active_learning.replay` looks for `copper_spall_sep2025.csv` unless you pass `--data`. It requires a unique `Filename`, a `Material` label, the numeric design columns selected by `--features`, and `Spall Strength (GPa)`. The default design column is `Energy (mJ)`.

`Spall_analysis/Combined_data_representations_v_1.py` and `ML_operations.example_usage` use `copper_spall_aug2025.csv` by default. The plotting script accepts `--data`. Both workflows require the columns used by the chosen analysis, including the spall strength and shock-stress fields.
