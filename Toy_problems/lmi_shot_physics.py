"""One-dimensional loading and HELIX-style pullback checks for the LMI toy."""

from dataclasses import dataclass
from math import isfinite

from scipy.optimize import brentq


@dataclass(frozen=True)
class Hugoniot:
    """Linear shock-velocity Hugoniot with density and velocities in SI units."""

    density_kg_m3: float
    c0_m_s: float
    slope: float

    def __post_init__(self):
        if not all(isfinite(value) for value in (self.density_kg_m3, self.c0_m_s, self.slope)):
            raise ValueError("Hugoniot coefficients must be finite.")
        if self.density_kg_m3 <= 0 or self.c0_m_s <= 0 or self.slope < 0:
            raise ValueError("Density and C0 must be positive and the slope must be nonnegative.")

    def compression_pa(self, particle_speed_m_s: float) -> float:
        if not isfinite(particle_speed_m_s) or particle_speed_m_s < 0:
            raise ValueError("Compressive particle speed must be finite and nonnegative.")
        shock_speed = self.c0_m_s + self.slope * particle_speed_m_s
        return self.density_kg_m3 * shock_speed * particle_speed_m_s

    def particle_speed(self, compression_pa: float) -> float:
        """Invert the linear Hugoniot without subtracting nearly equal roots."""
        if not isfinite(compression_pa) or compression_pa < 0:
            raise ValueError("Compressive stress must be finite and nonnegative.")
        stress_per_density = compression_pa / self.density_kg_m3
        return 2.0 * stress_per_density / (
            self.c0_m_s + (self.c0_m_s**2 + 4.0 * self.slope * stress_per_density)**0.5
        )


@dataclass(frozen=True)
class ImpactState:
    target_particle_velocity_m_s: float
    interface_stress_gpa: float


def planar_impact(flyer_speed_m_s: float, flyer: Hugoniot, target: Hugoniot) -> ImpactState:
    """Match compressive interface stress for ideal normal plate impact."""
    if not isfinite(flyer_speed_m_s) or flyer_speed_m_s < 0:
        raise ValueError("Flyer speed must be finite and nonnegative.")
    if flyer_speed_m_s == 0:
        return ImpactState(0.0, 0.0)

    def stress_residual(particle_speed):
        return target.compression_pa(particle_speed) - flyer.compression_pa(
            flyer_speed_m_s - particle_speed
        )

    interface_speed = brentq(stress_residual, 0.0, flyer_speed_m_s)
    return ImpactState(interface_speed, target.compression_pa(interface_speed) / 1e9)


def stress_from_plateau(plateau_velocity_m_s: float, target: Hugoniot) -> float:
    """Estimate the reported peak shock stress using free-surface doubling."""
    return target.compression_pa(plateau_velocity_m_s / 2.0) / 1e9


@dataclass(frozen=True)
class PullbackResponse:
    spall_strength_gpa: float | None
    tensile_strain_rate_s_1: float | None


def pullback_response(
    plateau_velocity_m_s: float,
    minimum_velocity_m_s: float,
    duration_ns: float,
    density_kg_m3: float,
    acoustic_speed_m_s: float,
) -> PullbackResponse:
    """Calculate the HELIX quantities from one linear P2–P3 segment.

    The spall field is missing when the segment fails the positive-minimum
    check. A falling segment can still supply a tensile strain rate.
    """
    for label, value in (
        ("Plateau velocity", plateau_velocity_m_s),
        ("Pullback duration", duration_ns),
        ("Density", density_kg_m3),
        ("Acoustic speed", acoustic_speed_m_s),
    ):
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{label} must be finite and positive.")
    if not isfinite(minimum_velocity_m_s):
        raise ValueError("A supplied pullback minimum must be finite.")

    drop_m_s = plateau_velocity_m_s - minimum_velocity_m_s
    if drop_m_s <= 0:
        return PullbackResponse(None, None)

    strain_rate = drop_m_s / (duration_ns * 1e-9) / (2.0 * acoustic_speed_m_s)
    if minimum_velocity_m_s <= 0:
        return PullbackResponse(None, strain_rate)

    spall_strength = 0.5 * density_kg_m3 * acoustic_speed_m_s * drop_m_s / 1e9
    return PullbackResponse(spall_strength, strain_rate)


@dataclass(frozen=True)
class ReleaseWindow:
    shock_arrival_ns: float
    plateau_duration_ns: float
    overlap_start_ns: float | None
    overlap_end_ns: float | None


def release_window(
    impact: ImpactState,
    flyer_speed_m_s: float,
    flyer: Hugoniot,
    target: Hugoniot,
    flyer_thickness_um: float,
    target_thickness_um: float,
) -> ReleaseWindow:
    """Use the HELIX constant-speed release-fan timing approximation.

    Overlap times are measured relative to shock arrival at the target rear
    surface and represent a candidate window for a pullback.
    """
    if not all(isfinite(h) and h > 0 for h in (flyer_thickness_um, target_thickness_um)):
        raise ValueError("Both thicknesses must be finite and positive.")
    up_target = impact.target_particle_velocity_m_s
    up_flyer = flyer_speed_m_s - up_target
    if not all(isfinite(u) and u > 0 for u in (up_target, up_flyer)):
        raise ValueError("Release timing requires compressive particle velocities.")

    shock_flyer = flyer.c0_m_s + flyer.slope * up_flyer
    shock_target = target.c0_m_s + target.slope * up_target
    if shock_flyer <= up_flyer or shock_target <= up_target:
        raise ValueError("The linear Hugoniot predicts an invalid compression state.")
    head_flyer = flyer.c0_m_s + 2 * flyer.slope * up_flyer
    head_target = target.c0_m_s + 2 * target.slope * up_target
    h_flyer = flyer_thickness_um * 1e-6
    h_target = target_thickness_um * 1e-6
    shock_arrival = h_target / shock_target

    def crossing_arrival(release_flyer, release_target):
        interface_arrival = h_flyer / shock_flyer + h_flyer / release_flyer
        crossing_time = 0.5 * (h_target / release_target + interface_arrival + shock_arrival)
        crossing_depth = release_target * (crossing_time - interface_arrival)
        if not 0 < crossing_depth < h_target:
            return None
        return (crossing_time + (h_target - crossing_depth) / release_target - shock_arrival) * 1e9

    flyer_release = h_flyer / shock_flyer + h_flyer / head_flyer
    rear_departure = flyer_release + h_target / head_target - shock_arrival
    plateau_duration = max(0.0, min(rear_departure, 2 * h_target / head_target)) * 1e9
    start = crossing_arrival(head_flyer, head_target)
    end = crossing_arrival(flyer.c0_m_s, target.c0_m_s)
    if plateau_duration <= 0 or start is None or end is None or not 0 <= start < end:
        return ReleaseWindow(shock_arrival * 1e9, plateau_duration, None, None)
    return ReleaseWindow(shock_arrival * 1e9, plateau_duration, start, end)
