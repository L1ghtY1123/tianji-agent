"""Preserve raw cuRoboV2-Fast derivatives and prepare candidate execution trajectories."""

from dataclasses import dataclass

import numpy as np

from tianji_agent.algorithm_clients.curobov2fast.contracts import NativeTrajectory
from tianji_agent.algorithm_clients.curobov2fast.trajectory_interpolation import quintic_hermite_points


@dataclass(frozen=True, kw_only=True)
class RawTrajectory(NativeTrajectory):
    """Native samples plus exact derivatives, without execution point insertion."""

    velocities_rad_s: tuple[tuple[float, ...], ...]
    accelerations_rad_s2: tuple[tuple[float, ...], ...]
    terminal_state: dict | None = None

    def __post_init__(self):
        super().__post_init__()
        shape = np.asarray(self.positions_rad).shape
        for name in ("velocities_rad_s", "accelerations_rad_s2"):
            values = np.asarray(getattr(self, name), dtype=np.float64)
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{name} must match finite native trajectory positions")
            object.__setattr__(self, name, tuple(tuple(row) for row in values.tolist()))


def execution_phase(positions, raw_count, dt):
    """Keep the source sampling interval and every command row, in order."""
    return {
        "positions_rad": positions, "raw_dt": dt, "dt": dt,
        "raw_duration_s": (raw_count - 1) * dt,
        "command_duration_s": (len(positions) - 1) * dt,
        "raw_point_count": raw_count, "command_point_count": len(positions),
    }


def build_execution_phases(raw_phases, scale):
    """Grasp candidates arrive as native q/v/a. Interpolate each phase once."""
    phases = {}
    for name, raw in raw_phases.items():
        dt = raw["interpolation_dt_s"]
        command = quintic_hermite_points(
            raw["positions_rad"], raw["velocities_rad_s"], raw["accelerations_rad_s2"],
            sample_dt_s=dt, point_scale=scale,
        )
        phases[name] = execution_phase(command.tolist(), len(raw["positions_rad"]), dt)
    return phases
