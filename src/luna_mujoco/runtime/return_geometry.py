"""Limit the pre-return identity search to changes in the bound local collision map."""
from ..container_occupancy import completed_box_entries
from ..demo_transfer_verification import valid_container_entry


def return_geometry_tracks(context, capture, scene, lifecycle, reference, run_id):
    if not scene or not lifecycle:
        return None
    receipt = context.get('container_entry_receipt') or {}
    target, destination = receipt.get('target_id'), receipt.get('destination_id')
    if (not target or not destination or context.get('pending_landings')
            or receipt.get('source') != 'bound_container_release'
            or not valid_container_entry(receipt, target, destination, receipt.get('release_feedback_id'))
            or receipt.get('observation_id') not in (capture['observation_id'], capture.get('release_sample_id'))
            or receipt.get('generation') != capture['generation'] or scene.get('generation') != capture['generation']):
        return None
    world = scene.get('mapping_world') or {}
    if (world.get('run_id') != run_id or any(not world.get(k) or world[k] != capture.get(k)
            for k in ('bridge_instance_id', 'session_id', 'geometry_revision'))):
        return None
    layers = scene.get('object_layers', {}).get('entities', {})
    record = layers.get(target, {})
    coverage = scene.get('coverage', {})
    if (scene.get('exclusion_state') != 'released' or record.get('entry_receipt_id') != receipt['receipt_id']
            or record.get('release_binding_id') != receipt['binding_id'] or record.get('container_id') != destination
            or layers.get(destination, {}).get('status') not in {'observed', 'retained'}
            or 'missing_entity_ids' not in coverage or 'stale_entity_ids' not in coverage):
        return None
    tracks = { *coverage['missing_entity_ids'], *coverage['stale_entity_ids'], *lifecycle.get('changed_by_operation_ids', ()),
              *lifecycle.get('invalidated_entity_ids', ())}
    dated = reference['identity_references']
    receipts = completed_box_entries(reference['entities'])
    # A confirmed box entry has no further visual identity obligation.
    tracks.difference_update(receipts)
    tracks.discard(target)
    if not tracks <= dated.keys() or any(not (reference['entities'].get(i, {}).get('segmentation_query') or {}).get('scene_quote')
                                         for i in tracks):
        return None
    return tracks
