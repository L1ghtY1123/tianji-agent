"""Pure RGBD pixel geometry; images and calibration arrive through Base."""
import numpy as np

from ..errors import PerceptionError


def validate_capture(capture):
    try:
        views = capture["views"]
        if set(views) != {"1", "2", "3"}:
            raise PerceptionError("three registered RGBD views are required")
        calibration_ids = set()
        for camera_id, view in views.items():
            if (view["camera_id"] != camera_id or view["frame_id"] != capture["observation_id"]
                    or view["robot_generation"] != capture["generation"]
                    or not np.isfinite(view['capture_time']) or abs(view['capture_time'] - capture['time']) > .020001):
                raise PerceptionError("RGBD views must use the same capture identity and synchronized timestamps")
            if not view['calibration_id'] or view['geometry_revision'] != capture['geometry_revision']:
                raise PerceptionError('RGBD calibration revision mismatch')
            calibration_ids.add(view['geometry_revision'])
            depth, valid = view["depth_m"], view["valid_depth"]
            intrinsics = view["intrinsics"]
            shape = (intrinsics["height"], intrinsics["width"])
            transform = np.asarray(view["T_world_camera"], dtype=float)
            if view["rgb"].dtype != np.uint8 or view["rgb"].shape != shape + (3,):
                raise PerceptionError("invalid registered RGB image")
            if (depth.shape != shape or valid.shape != shape
                    or valid.dtype != bool or view.get("registered_to") != "rgb"
                    or transform.shape != (4, 4) or not np.isfinite(transform).all()
                    or not np.allclose(transform[3], [0, 0, 0, 1])
                    or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)
                    or min(intrinsics["fx"], intrinsics["fy"]) <= 0
                    or any(not np.isfinite(intrinsics[key]) for key in ("fx", "fy", "cx", "cy"))):
                raise PerceptionError("invalid registered RGBD calibration or array")
            for arm, feedback in view['arms'].items():
                if not np.allclose(view["robot_joints_deg"][arm], np.degrees(feedback["joints_rad"]), atol=1e-6):
                    raise PerceptionError("RGBD robot feedback does not match captured telemetry")
        if len(calibration_ids) != 1:
            raise PerceptionError("RGBD calibration identity mismatch")
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        raise PerceptionError("invalid registered RGBD capture") from error


def mask_touches_frame(mask):
    return mask[[0, -1], :].any() or mask[:, [0, -1]].any()


def clipped_mask_views(entries):
    clipped = set()
    for entry in entries:
        mask = np.asarray(entry.get('silhouette_mask', entry['mask']), dtype=bool)
        if mask_touches_frame(mask):
            clipped.add(entry['camera_id'])
    return clipped


def _immutable(array):
    result = np.ascontiguousarray(array).copy()
    result.setflags(write=False)
    return result


def letterbox_view(view, width=640, height=480):
    """Pad registered RGBD and masks without scaling or inventing depth samples."""
    source_height, source_width = view["depth_m"].shape
    if source_width > width or source_height > height:
        raise ValueError("registered view is larger than the mapper resolution")
    top, left = (height - source_height) // 2, (width - source_width) // 2
    result = dict(view)
    result["intrinsics"] = {**view["intrinsics"], "cx": view["intrinsics"]["cx"] + left,
                            "cy": view["intrinsics"]["cy"] + top, "width": width, "height": height}
    for key in ("rgb", "depth_m", "valid_depth", "robot_mask"):
        if key not in view:
            continue
        source = np.asarray(view[key])
        shape = (height, width) + source.shape[2:]
        padded = np.zeros(shape, dtype=source.dtype)
        padded[top:top + source_height, left:left + source_width] = source
        result[key] = _immutable(padded)
    result["instance_masks"] = {}
    for instance_id, mask in view.get("instance_masks", {}).items():
        padded = np.zeros((height, width), dtype=bool)
        padded[top:top + source_height, left:left + source_width] = mask
        result["instance_masks"][instance_id] = _immutable(padded)
    return result


def deproject_view(view, mask=None):
    """Visible measured points in world metres; never generates hidden surfaces."""
    depth = np.asarray(view["depth_m"])
    valid = np.asarray(view["valid_depth"], dtype=bool) & np.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid = valid & np.asarray(mask, dtype=bool)
    rows, columns = np.nonzero(valid)
    return deproject_pixels(view, rows, columns)


def deproject_pixels(view, rows, columns):
    """Transform already selected valid depth pixels, preserving their order."""
    z = np.asarray(view["depth_m"])[rows, columns]
    intrinsics = view["intrinsics"]
    points = np.column_stack(((columns - intrinsics["cx"]) * z / intrinsics["fx"],
                              (rows - intrinsics["cy"]) * z / intrinsics["fy"], z))
    transform = np.asarray(view["T_world_camera"], dtype=float)
    return (points @ transform[:3, :3].T + transform[:3, 3]).astype(np.float32)
