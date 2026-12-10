"""Translate physics requests into shot commands for the offline HELIX twin."""

from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

import numpy as np

from . import lmi_digital_twin as twin
from .lmi_shot_physics import planar_impact, stress_from_plateau


@dataclass(frozen=True)
class StressShot:
    target_stress_gpa: float
    flyer_speed_m_s: float
    angle_deg: float


@dataclass(frozen=True)
class StressRateSetting:
    stress_command: StressShot
    target_thickness_um: float
    nominal_strain_rate_s1: float
    nominal_spall_resolved: bool


def median_launch_speeds():
    return np.array([twin.calibrated_launch(angle, 0.5)[1] for angle in twin.FLYER_ANGLES_DEG])


def calibrated_stress_range():
    """Return the nominal stress span of the measured launch settings."""
    speeds = median_launch_speeds()
    return tuple(
        planar_impact(speed, twin.ALUMINUM, twin.COPPER).interface_stress_gpa
        for speed in (speeds[-1], speeds[0])
    )


def plan_stress_shot(target_stress_gpa: float) -> StressShot:
    """Invert impedance matching and the median flyer launch calibration."""
    low, high = calibrated_stress_range()
    if not low <= target_stress_gpa <= high:
        raise ValueError(f"Request a target stress within the calibration span of {low:.6f}–{high:.6f} GPa.")
    stress_pa = target_stress_gpa * 1e9
    speed = twin.ALUMINUM.particle_speed(stress_pa) + twin.COPPER.particle_speed(stress_pa)
    speeds = median_launch_speeds()
    if not np.all(np.diff(speeds) < 0):
        raise ValueError("The median flyer speed must decrease with angle to invert this calibration.")
    angle = np.interp(speed, speeds[::-1], twin.FLYER_ANGLES_DEG[::-1])
    return StressShot(float(target_stress_gpa), speed, float(angle))


def nominal_stress_rate_settings(
    target_stress_gpa: float, target_thicknesses_um: Iterable[float]
) -> tuple[StressRateSetting, ...]:
    """Evaluate the discrete target gauges with a nominal pullback slope."""
    command = plan_stress_shot(target_stress_gpa)
    thicknesses = sorted(set(target_thicknesses_um))
    if not thicknesses:
        raise ValueError("Supply at least one Cu target thickness in micrometers.")
    settings = []
    for thickness in thicknesses:
        shot = twin.nominal_shot(command.angle_deg, target_thickness_um=thickness)
        if shot[twin.STRAIN] is not None:
            settings.append(StressRateSetting(command, thickness, shot[twin.STRAIN], shot["Spall_OK"]))
    return tuple(settings)


def plan_stress_rate_shot(
    target_stress_gpa: float,
    target_strain_rate_s1: float,
    *,
    target_thicknesses_um: Iterable[float],
    strain_rate_tolerance_s1: float,
) -> StressRateSetting:
    """Pick the closest nominal rate from supplied gauges within the requested tolerance."""
    if not isfinite(target_strain_rate_s1) or target_strain_rate_s1 <= 0:
        raise ValueError("The requested tensile strain rate must be finite and positive.")
    if not isfinite(strain_rate_tolerance_s1) or strain_rate_tolerance_s1 < 0:
        raise ValueError("The strain rate tolerance must be finite and nonnegative.")
    settings = nominal_stress_rate_settings(target_stress_gpa, target_thicknesses_um)
    if not settings:
        raise ValueError("The twin predicts no pullback slope for the supplied gauges at this stress.")
    closest = min(settings, key=lambda setting: abs(setting.nominal_strain_rate_s1 - target_strain_rate_s1))
    if abs(closest.nominal_strain_rate_s1 - target_strain_rate_s1) > strain_rate_tolerance_s1:
        raise ValueError(
            f"The closest nominal rate is {closest.nominal_strain_rate_s1:.6g} s⁻¹ "
            f"at {closest.target_thickness_um:g} µm and is outside the requested tolerance."
        )
    return closest


def forecast_achieved_stress(command: StressShot):
    """Sample the estimated achieved stress from the launch and diagnostic calibration."""
    launch_quantiles = (np.arange(9) + 0.5) / 9
    scale_quantiles = (np.arange(3) + 0.5) / 3
    scales = 1.0 + (2.0 * scale_quantiles - 1.0) * np.sqrt(3.0) * twin.VELOCITY_SCALE_SD
    achieved = []
    for quantile in launch_quantiles:
        _, speed = twin.calibrated_launch(command.angle_deg, quantile)
        impact = planar_impact(speed, twin.ALUMINUM, twin.COPPER)
        for scale in scales:
            plateau = 2.0 * impact.target_particle_velocity_m_s * scale
            achieved.append(stress_from_plateau(plateau, twin.COPPER))
    return np.array(achieved)
