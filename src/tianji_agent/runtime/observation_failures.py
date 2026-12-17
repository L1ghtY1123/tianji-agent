"""Name the missing visual evidence. Infrastructure errors are handled by their owner."""

VISUAL_GAPS = {
    'visibility': {
        'required_initial_subject_not_visible', 'initial_subject_unconfirmed',
        'visual_candidate_empty_mask', 'objects_head_mask_missing',
    },
    'identity': {
        'source_objects_unknown', 'observed_instance_missing_or_ambiguous', 'target_identity_unresolved',
        'task_grounding_unknown', 'instance_registration_unconfirmed', 'visual_identity_unknown',
        'visual_identity_conflict', 'current_target_identity_missing', 'recovery_target_not_identified',
        'compiled_destination_or_current_identity_unavailable', 'identity_unresolved_conflict',
        'unpack_product_not_localized', 'target_spatial_order_unconfirmed',
        'semantic_scene_identity_unresolved',
    },
    'object_geometry': {
        'task_target_geometry_unknown', 'current_target_geometry_required', 'ranked_target_not_measured',
        'perception_depth_insufficient', 'local_object_depth_missing', 'grasp_view_has_insufficient_mask_points',
        'instance_visible_depth_insufficient', 'instance_visible_depth_insufficient_above_support',
        'cad_pose_visible_depth_insufficient', 'cad_pose_depth_disagreement', 'associated_mask_depth_components_disagree',
        'obb_footprint_unobservable', 'obb_requires_measured_surface',
        'object_obb_layer_unavailable', 'object_requires_current_measured_obb', 'invalid_obb_dimensions',
        'measured_object_geometry_required', 'current_spatial_bounds_missing',
        'source_distance_unmeasured', 'grasp_view_changed', 'registration_requires_measured_view',
        'grasp_view_depth_invalid',
    },
    'support_geometry': {
        'observed_support_unknown', 'observed_support_current_geometry_required', 'source_support_unobservable',
        'source_support_measurement_stale',
        'current_support_identity_missing', 'current_box_interior_missing',
        'bin_pose_floor_and_rim_unobservable', 'table_unobservable', 'demo_objects_table_unobservable',
        'demo_objects_table_footprint_insufficient', 'table_reference_mask_insufficient',
        'measured_table_region_requires_identified_rgbd_support', 'placement_horizontal_surface_unobserved',
        'placement_reference_geometry_missing', 'placement_support_geometry_missing', 'placement_region_semantics_unknown', 'table_marker_color_ambiguous',
    },
    'scene_coverage': {'return_geometry_unconfirmed', 'collision_objects_incomplete'},
    'inventory': {
        'remaining_input_unlocalized', 'source_visibility_unconfirmed', 'collection_inventory_incomplete',
        'delivery_station_clearance_unconfirmed',
    },
    'skill_result': {'unpack_input_unobservable', 'unpack_visual_unconfirmed', 'placement_unobservable'},
}
GAP_BY_CODE = {code: kind for kind, codes in VISUAL_GAPS.items() for code in codes}


def observation_gap(evidence):
    if evidence.get('failure_source') == 'tianji_base':
        return None
    reason = str(evidence.get('reason') or '')
    code = str(evidence.get('error_code') or reason).partition(':')[0]
    details = evidence.get('details') or {}
    if code == 'observation_unchanged_since_failed_analysis':
        reason = str(details.get('previous_failure') or '')
        code = reason.partition(':')[0]
    if code == 'cad_pose_estimation_failed':
        # The same outer exception carries missing depth, GPU pressure, HTTP failures and registry errors.
        inner = reason.split(':', 2)
        if len(inner) > 1 and inner[1].strip() == 'insufficient_depth':
            return 'object_geometry'
        return None
    if code == 'task_completion_unconfirmed':
        required = [c for c in details.get('diagnostic_checks', ()) if c.get('required')]
        pending = [c for c in required if c.get('status') != c.get('expected_status', 'yes')]
        if pending and all(c.get('status') == 'unknown' and (
                c.get('name', '').startswith('visual_completion_')
                or c.get('name') == 'source_has_remaining_input') for c in pending):
            return 'skill_result'
        return None
    if code == 'delivery_station_clearance_unconfirmed' and evidence.get('station_state') == 'PRESENT':
        return None
    return GAP_BY_CODE.get(code)
