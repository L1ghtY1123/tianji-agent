"""Operator task regions and observation poses; physical scenes run in Simulation."""
from ..paths import PROJECT_ROOT
import json
from pathlib import Path

ROOT = PROJECT_ROOT
CONFIG_PATH = ROOT / "config/workcell/station.json"


def load_workcell_config(path=CONFIG_PATH):
    with Path(path).open(encoding="utf-8") as source:
        return json.load(source)


def configured_region(config=None):
    """Return operator-defined intent for an unmarked square, not measured support."""
    config = load_workcell_config() if config is None else config
    region = config['destination']
    center = list(region['center_world_xy_m'])
    half = region["size_m"] / 2
    polygon = [[center[0] + x, center[1] + y]
               for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]
    return {"region_id": region["region_id"], "center_world_xy_m": center, "size_m": region["size_m"],
            "region_polygon_world_xy_m": polygon,
            "physical_marker": False, "source": "configured_destination_intent"}


def load_observation_joints(config=None):
    """Use the active station's calibrated resource for both planning and startup."""
    config = load_workcell_config() if config is None else config
    path = ROOT / config["observation_poses_resource"]
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("model_validated") is not True:
        raise ValueError("demo_observation_poses_require_model_validation")
    return record["joints_rad"]


def configured_observation_poses(config=None):
    from ..planning.observation_motion import observation_poses

    return observation_poses({"observation": load_observation_joints(config)})
