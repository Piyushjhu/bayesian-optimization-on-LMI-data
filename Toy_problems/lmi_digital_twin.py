"""Offline shot-summary toy for a fixed 100 µm Al flyer and C110-H02 Cu."""

import numpy as np

if __package__:
    from .lmi_shot_physics import Hugoniot, planar_impact, pullback_response, release_window, stress_from_plateau
else:
    from lmi_shot_physics import Hugoniot, planar_impact, pullback_response, release_window, stress_from_plateau

ANGLE_MIN = 30.0
ANGLE_MAX = 40.0
ANGLE_COLUMN = "Waveplate_Angle (Degrees)"
FLYER_THICKNESS_UM = 100.0
TARGET_THICKNESS_UM = 508.0

# Nominal EOS coefficients from HELIX v2's material_properties configuration.
ALUMINUM = Hugoniot(2700.0, 5240.0, 1.34)
COPPER = Hugoniot(8960.0, 3950.0, 1.49)
COPPER_ACOUSTIC_SPEED = 3950.0

# Digitized from the published calibration, DOI 10.1007/s40192-026-00482-1.
# Panel 4(a) is delivered energy. Figure 13 points are the discernible Al
# marker centers, rounded to m/s. Overlapping markers can obscure some shots.
ENERGY_ANGLES_DEG = (30.0, 33.0, 35.0, 40.0)
ENERGY_MJ = (870.0, 644.0, 439.0, 220.0)
FLYER_ANGLES_DEG = (30.0, 32.5, 35.0, 37.5, 40.0)
AL_FLYER_SPEEDS_M_S = (
    (484, 495, 509, 516, 527, 544, 544, 570),
    (334, 447, 453, 534, 540),
    (287, 319, 330, 343, 370, 393, 405),
    (242, 254, 261, 288, 301, 447),
    (109, 114, 122, 125, 128, 131, 142),
)

# These values define the synthetic pullback and diagnostic error model.
AVAILABLE_DROP_FRACTION = 0.50
VELOCITY_SCALE_SD = 0.02

STRESS = "Peak_Shock_Stress_GPa_Final"
STRESS_SD = "Peak_Shock_Stress_Uncertainty_GPa_Final"
STRAIN = "Strain_Rate_s1_Final"
STRAIN_SD = "Strain_Rate_Uncertainty_s1_Final"
SPALL = "Spall_Strength_GPa_Final"
SPALL_SD = "Spall_Strength_Uncertainty_GPa_Final"


def calibrated_launch(angle_deg: float, quantile: float) -> tuple[float, float]:
    """Return nominal energy and a flyer speed within the interpolated scatter."""
    if not ANGLE_MIN <= angle_deg <= ANGLE_MAX:
        raise ValueError(f"Waveplate angle must be between {ANGLE_MIN:g} and {ANGLE_MAX:g} degrees.")
    if not 0 <= quantile <= 1:
        raise ValueError("The flyer-speed quantile must be in [0, 1].")
    energy = float(np.interp(angle_deg, ENERGY_ANGLES_DEG, ENERGY_MJ))
    quantile_speeds = [np.quantile(speeds, quantile) for speeds in AL_FLYER_SPEEDS_M_S]
    speed = float(np.interp(angle_deg, FLYER_ANGLES_DEG, quantile_speeds))
    return energy, speed


def _shot(angle_deg: float, quantile: float, velocity_scale: float, target_thickness_um: float) -> dict:
    energy, speed = calibrated_launch(angle_deg, quantile)
    impact = planar_impact(speed, ALUMINUM, COPPER)
    timing = release_window(
        impact, speed, ALUMINUM, COPPER, FLYER_THICKNESS_UM, target_thickness_um
    )
    shot = {
        ANGLE_COLUMN: angle_deg,
        "Laser_Target_Energy (mJ)": energy,
        "Flyer_Velocity_m_s": speed,
        "Flyer_material": "Al",
        "Flyer_Thickness (um)": FLYER_THICKNESS_UM,
        "Material": "Cu",
        "Target_Grade": "C110-H02",
        "Target_Thickness_um": target_thickness_um,
        "Interface_Stress_GPa": impact.interface_stress_gpa,
        "Shock_Arrival_ns": timing.shock_arrival_ns,
        "Plateau_Duration_ns": timing.plateau_duration_ns,
        "Release_Overlap_Start_ns": timing.overlap_start_ns,
        "Release_Overlap_End_ns": timing.overlap_end_ns,
        "Plateau Mean Velocity (m/s)": None,
        "Pullback_Minimum_m_s": None,
        "Pullback_Duration_ns": None,
        "Processing_Status": "Unresolved pullback",
        "Spall_OK": False,
        STRESS: None, STRESS_SD: None,
        STRAIN: None, STRAIN_SD: None,
        SPALL: None, SPALL_SD: None,
        "Uncertainty_Method": "Synthetic 1 SD shared velocity-scale error",
    }
    if timing.plateau_duration_ns <= 0:
        shot["Processing_Status"] = "Release overtakes compression"
        return shot

    plateau = 2.0 * impact.target_particle_velocity_m_s
    measured_plateau = plateau * velocity_scale
    up_measured = measured_plateau / 2.0
    stress_sd = COPPER.density_kg_m3 * (
        COPPER.c0_m_s + 2.0 * COPPER.slope * up_measured
    ) * up_measured * VELOCITY_SCALE_SD / 1e9
    shot.update({
        "Plateau Mean Velocity (m/s)": measured_plateau,
        STRESS: stress_from_plateau(measured_plateau, COPPER),
        STRESS_SD: stress_sd,
    })
    if timing.overlap_start_ns is None or timing.overlap_end_ns is None:
        return shot

    window_width = timing.overlap_end_ns - timing.overlap_start_ns
    available_drop = AVAILABLE_DROP_FRACTION * plateau
    # An illustrative strength curve for the policy comparison.
    strength_gpa = 1.40 + 0.20 * np.exp(-0.5 * ((impact.interface_stress_gpa - 4.25) / 0.75)**2)
    required_drop = float(2e9 * strength_gpa / (COPPER.density_kg_m3 * COPPER_ACOUSTIC_SPEED))
    spall_occurs = required_drop <= available_drop
    drop = min(required_drop, available_drop)
    duration = window_width * (drop / available_drop)
    minimum = (plateau - drop) * velocity_scale
    response = pullback_response(
        measured_plateau, minimum, duration, COPPER.density_kg_m3, COPPER_ACOUSTIC_SPEED
    )
    spall = response.spall_strength_gpa if spall_occurs else None
    strain = response.tensile_strain_rate_s_1
    shot.update({
        "Pullback_Minimum_m_s": minimum,
        "Pullback_Duration_ns": duration,
        "Processing_Status": "Spall resolved" if spall is not None else "No spall under toy rule",
        "Spall_OK": spall is not None,
        SPALL: spall,
        SPALL_SD: None if spall is None else spall * VELOCITY_SCALE_SD,
        STRAIN: strain,
        STRAIN_SD: None if strain is None else strain * VELOCITY_SCALE_SD,
    })
    return shot


def simulate_shot(
    angle_deg: float,
    rng: np.random.Generator,
    *,
    target_thickness_um: float = TARGET_THICKNESS_UM,
) -> dict:
    """Sample a repeat shot at an angle using a shared, bounded velocity error."""
    half_width = np.sqrt(3.0) * VELOCITY_SCALE_SD
    scale = rng.uniform(1.0 - half_width, 1.0 + half_width)
    return _shot(angle_deg, rng.random(), scale, target_thickness_um)


def nominal_shot(
    angle_deg: float, *, target_thickness_um: float = TARGET_THICKNESS_UM
) -> dict:
    """Deterministic median-launch, noise-free reference for evaluating the toy."""
    return _shot(angle_deg, 0.5, 1.0, target_thickness_um)
