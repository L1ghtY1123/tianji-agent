"""Check a current Responses ranking in the calibrated head-image direction frame."""
import math

from ...geometry.projection import horizontal_image_position


def current_spatial_order(direction, ranked_groups, result, capture):
    """Check only the requested targets on this exposure. Responses owns their identities."""
    names = result.evidence['scene']['group_names']
    groups = {g.group_id: g for g in result.groups}
    matches = {m.group_id: m for m in result.history_matches}
    view = capture['views']['3']
    pixels = []
    for name in ranked_groups:
        key = names.get(name)
        group = groups.get(key)
        if group is None or group.observation_id != capture['observation_id']:
            break
        center = group.geometry_evidence.get('visible_surface_center_world_m')
        if center is None:
            break
        x = horizontal_image_position(view, matches[key].evidence['boxes'], center)
        if x is None or not math.isfinite(x):
            break
        pixels.append(math.floor(x * view['intrinsics']['width']))
    pairs = zip(pixels, pixels[1:])
    ordered = all(a < b if direction == 'left_to_right' else a > b for a, b in pairs)
    return {'direction': direction, 'ranked_groups': ranked_groups, 'horizontal_pixels': pixels,
            'confirmed': len(pixels) == len(ranked_groups) and ordered}
