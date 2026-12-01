"""Present scoped RGBD and measured subject boxes without assigning identities."""
import base64
import hashlib
import json
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CAMERA_ROLES = {'1': 'right wrist, arm B', '2': 'left wrist, arm A', '3': 'head'}


def subject_description(label, camera, box):
    """Describe the exact image annotation without asserting physical identity."""
    coordinates = ', '.join(f'{value:.3f}' for value in box)
    return (f'Label {label} in camera {camera} ({CAMERA_ROLES[camera]}). '
            f'Image box [left, top, right, bottom] = [{coordinates}] in normalized image coordinates.')


def image_part(array):
    stream = BytesIO()
    pixels = np.asarray(array)
    image = Image.fromarray(pixels)
    if image.mode == 'RGB':
        image.save(stream, format='WEBP', lossless=True, method=0)
        media_type = 'image/webp'
    else:
        image.save(stream, format='PNG', compress_level=1)
        media_type = 'image/png'
    return {'type': 'input_image', 'image_url': f'data:{media_type};base64,'
            + base64.b64encode(stream.getvalue()).decode('ascii'), 'detail': 'high'}


def draw_subject_annotations(rgb, masks, boxes):
    """Anchor each label on its own segmented surface, including hollow containers."""
    from scipy.ndimage import binary_erosion, distance_transform_edt

    palette = ((255, 220, 0), (0, 240, 240), (255, 100, 60), (220, 110, 255), (180, 255, 80))
    colors = {label: palette[int(hashlib.sha256(str(label).encode()).hexdigest()[:8], 16) % len(palette)]
              for label in boxes}
    result = np.asarray(rgb).copy()
    anchors = {}
    for label, value in masks.items():
        mask = np.asarray(value, dtype=bool)
        rows = np.flatnonzero(mask.any(axis=1))
        if not len(rows):
            continue
        columns = np.flatnonzero(mask.any(axis=0))
        # The surrounding zero pixels preserve distances when a mask touches a frame edge.
        top, left = max(0, rows[0] - 1), max(0, columns[0] - 1)
        patch = np.s_[top:rows[-1] + 2, left:columns[-1] + 2]
        region = mask[patch]
        result[patch][region & ~binary_erosion(region)] = colors[label]
        distances = distance_transform_edt(region)
        y, x = np.unravel_index(np.argmax(distances), region.shape)
        anchors[label] = (top + y, left + x, distances[y, x])
    image = Image.fromarray(result)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    width, height = image.size
    for label, box in boxes.items():
        x1, y1, x2, y2 = box
        if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
            raise ValueError('invalid_visual_subject_box')
        color = colors[label]
        draw.rectangle((int(x1 * width), int(y1 * height), min(width - 1, int(x2 * width)),
                        min(height - 1, int(y2 * height))), outline=color, width=2)
        bounds = draw.textbbox((0, 0), str(label), font=font)
        label_width, label_height = bounds[2] - bounds[0] + 6, bounds[3] - bounds[1] + 6
        leader = None
        if label in anchors:
            # A box may enclose contents. Place its label in the widest patch
            # of the actual subject, never at the box centre or on a hole.
            y, x, radius = anchors[label]
            left, top = int(x) - label_width // 2, int(y) - label_height // 2
            if (max(label_width, label_height) / 2 > radius
                    or label_width > (x2 - x1) * width * .6):
                # Long archive IDs must not hide a small object's appearance.
                leader = (int(x), int(y))
                left, top = int(x1 * width), int(y1 * height) - label_height
        else:
            left, top = int(x1 * width), int(y1 * height) - label_height
        left = max(0, min(left, width - label_width))
        top = max(0, min(top, height - label_height))
        if leader is not None:
            draw.line((leader, (left + label_width // 2, top + label_height)), fill=color, width=1)
        draw.rectangle((left, top, left + label_width, top + label_height), fill=(0, 0, 0), outline=color, width=1)
        draw.text((left + 3 - bounds[0], top + 3 - bounds[1]), str(label), font=font, fill=color)
    return np.asarray(image)


def image_content(array, **metadata):
    height, width = np.asarray(array).shape[:2]
    metadata['image_size_px'] = [width, height]
    if 'role' in metadata:
        role = metadata['role']
        prefix = 'current_' if role == 'current' else 'reference_'
        metadata['image_role'] = prefix + metadata['modality']
        metadata['frame_role'] = {
            'current': 'CURRENT', 'same_capture_reference': 'SAME_CAPTURE',
            'before_release': 'BEFORE', 'before_unpacking': 'BEFORE',
        }.get(role, 'DATED_REFERENCE')
    elif metadata.get('modality') == 'catalog_reference':
        metadata.update(image_role='catalog_reference', frame_role='STATIC_REFERENCE')
    return [{'type': 'input_text', 'text': json.dumps(metadata, ensure_ascii=False)}, image_part(array)]


def subject_detail_content(capture, camera, label, mask, *, role='current'):
    """Send one RGB detail with the measured silhouette outlined outside the subject."""
    from scipy.ndimage import binary_dilation
    from .visual_identity import mask_box

    view = capture['views'][camera]
    mask = np.asarray(mask, dtype=bool)
    height, width = mask.shape
    source_box = mask_box(mask)
    left, top, right, bottom = source_box
    x1, y1 = max(0, int(left * width) - 8), max(0, int(top * height) - 8)
    x2, y2 = min(width, int(np.ceil(right * width)) + 8), min(height, int(np.ceil(bottom * height)) + 8)
    detail_mask = mask[y1:y2, x1:x2]
    boxes = {label: mask_box(detail_mask)}
    rgb = view['rgb'][y1:y2, x1:x2].copy()
    rgb[binary_dilation(detail_mask) & ~detail_mask] = (249, 173, 20)
    image = Image.fromarray(rgb)
    scale = max(1., min(3., 240 / max(image.size)))
    if scale > 1:
        image = image.resize(tuple(round(side * scale) for side in image.size), Image.Resampling.LANCZOS)
    common = {'role': role, 'camera_id': camera, 'camera_role': CAMERA_ROLES[camera],
        'observation_id': capture['observation_id'], 'generation': capture['generation'],
        'time_s': capture.get('time'), 'subject': label, 'subject_boxes': boxes,
        'subject_mask_labels': [label], 'crop_pixels': [x1, y1, x2, y2],
        'source_image_size_px': [width, height], 'source_subject_box': source_box,
        'box_coordinates': 'normalized [left, top, right, bottom] in THIS cropped image',
        'input_scope': view.get('scope_source', 'full_camera_frame'),
        'annotation': 'RGB subject detail. The label is in the adjacent metadata. An amber exterior contour marks this subject.'}
    return image_content(image, modality='rgb', excluded_pixels='unobserved', **common)


def gripper_detail_content(capture, arm):
    """Camera-calibrated close view of the hand; no object identity is assumed."""
    camera = {'A': '2', 'B': '1'}[arm]
    view = capture.get('views', {}).get(camera, {})
    tcp = capture.get('arms', {}).get(arm, {}).get('tcp')
    if tcp is None or any(key not in view for key in ('rgb', 'T_world_camera', 'intrinsics')):
        return []
    point = np.linalg.inv(np.asarray(view['T_world_camera'])) @ np.r_[np.asarray(tcp)[:3, 3], 1.]
    if not np.isfinite(point).all() or point[2] <= 0:
        return []
    k = view['intrinsics']
    u, v = k['fx'] * point[0] / point[2] + k['cx'], k['fy'] * point[1] / point[2] + k['cy']
    # 11 cm spans the finger contact area without resizing away thin material.
    dx, dy = k['fx'] * .055 / point[2], k['fy'] * .055 / point[2]
    height, width = view['rgb'].shape[:2]
    x1, x2 = max(0, int(u - dx)), min(width, int(u + dx))
    y1, y2 = max(0, int(v - dy)), min(height, int(v + dy))
    if x2 <= x1 or y2 <= y1:
        return []
    return image_content(view['rgb'][y1:y2, x1:x2], modality='rgb', role='current', camera_id=camera,
        arm=arm, observation_id=capture['observation_id'],
        generation=capture.get('generation'), time_s=capture.get('time'),
        crop_pixels=[x1, y1, x2, y2], source_image_size_px=[width, height],
        annotation='Unscaled close view of the finger contact area around the calibrated front TCP.')


def placement_detail_content(capture, regions, masks, target, support):
    """Show one current RGB crop containing the target mask and the physical patch outline."""
    best = None
    for cam, patches in regions.items():
        mask = masks.get(cam, {}).get('ID' + target)
        if mask is None or not np.any(mask) or not patches or cam not in capture['views']:
            continue
        rows, cols = np.nonzero(mask)
        height, width = mask.shape
        polygon = np.asarray(patches[0]['polygon']) * [width, height]
        if np.any(polygon.max(0) < 0) or np.any(polygon.min(0) >= [width, height]):
            continue
        full = bool(np.all(polygon >= 0) and np.all(polygon < [width, height]))
        score = (full, len(rows))
        if best is None or score > best[0]:
            best = score, cam, mask, polygon, rows, cols
    if best is None:
        return []
    _, cam, mask, polygon, rows, cols = best
    rgb = np.asarray(capture['views'][cam]['rgb']).copy()
    support_mask = masks.get(cam, {}).get('ID' + support)
    if support_mask is not None:
        rgb[support_mask] = (.68 * rgb[support_mask] + .32 * np.array([40, 230, 50])).astype(np.uint8)
    rgb[mask] = (.45 * rgb[mask] + .55 * np.array([255, 100, 0])).astype(np.uint8)
    image = Image.fromarray(rgb)
    height, width = mask.shape
    lo = np.maximum([0, 0], np.floor(np.minimum(polygon.min(0), [cols.min(), rows.min()])).astype(int) - 16)
    hi = np.minimum([width, height], np.ceil(np.maximum(polygon.max(0), [cols.max(), rows.max()])).astype(int) + 17)
    vertices = list(map(tuple, polygon))
    ImageDraw.Draw(image).line(vertices + vertices[:1], fill=(0, 255, 255), width=2)
    crop = image.crop((*lo.tolist(), *hi.tolist()))
    scale = min(4., 500 / max(crop.size))
    crop = crop.resize(tuple(max(1, round(v * scale)) for v in crop.size), Image.Resampling.BILINEAR)
    return image_content(np.asarray(crop),modality='rgb',role='current',camera_id=cam,
        observation_id=capture['observation_id'],generation=capture['generation'],
        crop_pixels=[*lo.tolist(),*hi.tolist()],subject='ID'+target,
        description=f'Magnified RGB. Orange tint marks target ID{target}. Green tint marks the visible '
                    f'surface of support ID{support}. The cyan quadrilateral is its A patch.')


def capture_content(capture, *, modalities=('rgb',), masks=None, boxes=None, role='current', camera_order=(),
                    subject_crops=False, regions=None):
    """Depth has a fixed display scale because Decisions accepts images, not float arrays.

    Encoding is explicit and identical across captures. No per-frame normalization,
    geometric statistics, filtering, registration or identity assignment occurs here.
    """
    if not set(modalities) <= {'rgb', 'mask', 'depth'}:
        raise ValueError('unknown_visual_modality')
    views = capture.get('views', {})
    cameras = sorted(views, key=lambda key: (key not in camera_order,
        camera_order.index(key) if key in camera_order else key))
    content = []
    for camera in cameras:
        view = views[camera]
        common = {'role': role, 'camera_id': camera, 'observation_id': capture.get('observation_id'),
                  'generation': capture.get('generation'), 'time_s': capture.get('time'),
                  'camera_role': CAMERA_ROLES.get(camera)}
        subject_boxes = dict((boxes or {}).get(camera, {}))
        for subject, mask in (masks or {}).get(camera, {}).items():
            if np.any(mask):
                from .visual_identity import mask_box
                subject_boxes[subject] = mask_box(mask)
        common.update(input_scope=view.get('scope_source', 'full_camera_frame'),
                      excluded_pixels='unobserved', subject_boxes=subject_boxes,
                      box_coordinates='normalized [left, top, right, bottom], origin at image top-left, x right, y down',
                      image_direction='Image left/right is local to this camera view. Robot left/right is named in camera_role.',
                      subject_mask_labels=[label for label, mask in (masks or {}).get(camera, {}).items() if np.any(mask)])
        if 'rgb' in modalities:
            rgb = draw_subject_annotations(view['rgb'], (masks or {}).get(camera, {}), subject_boxes)
            projected = (regions or {}).get(camera, [])
            if projected:
                from .observation_labels import raster_visual_annotations

                rgb = raster_visual_annotations(rgb, [], regions=projected, label_layout='near_box')
            region_metadata = {'projected_regions': projected} if projected else {}
            content.extend(image_content(rgb, modality='rgb', **common, **region_metadata))
            if subject_crops:
                height, width = view['rgb'].shape[:2]
                for subject, box in subject_boxes.items():
                    left, top, right, bottom = box
                    x1, y1 = max(0, int(left * width) - 8), max(0, int(top * height) - 8)
                    x2, y2 = min(width, int(np.ceil(right * width)) + 8), min(height, int(np.ceil(bottom * height)) + 8)
                    crop_mask = (masks or {}).get(camera, {}).get(subject)
                    crop = view['rgb'][y1:y2, x1:x2]
                    crop_masks = {subject: crop_mask[y1:y2, x1:x2]} if crop_mask is not None else {}
                    crop_boxes = {subject: [(left * width - x1) / (x2 - x1),
                        (top * height - y1) / (y2 - y1), (right * width - x1) / (x2 - x1),
                        (bottom * height - y1) / (y2 - y1)]}
                    crop = draw_subject_annotations(crop, crop_masks, crop_boxes)
                    content.extend(image_content(crop, modality='rgb', subject=subject,
                        crop_pixels=[x1, y1, x2, y2], source_image_size_px=[width, height],
                        **{**common, 'subject_boxes': crop_boxes,
                           'subject_mask_labels': [subject] if crop_mask is not None else [],
                           'annotation': 'labelled_subject_boundary'}))
        if 'mask' in modalities:
            for subject, mask in (masks or {}).get(camera, {}).items():
                if not np.any(mask):
                    continue
                content.extend(image_content(np.asarray(mask, dtype=bool).astype(np.uint8) * 255,
                    modality='mask', subject=subject, white='subject', black='other_pixels',
                    **{**common, 'subject_boxes': {subject: subject_boxes[subject]}, 'subject_mask_labels': [subject],
                       'excluded_pixels': 'mask black encodes other pixels'}))
        if 'depth' in modalities and 'depth_m' in view:
            depth = np.asarray(view['depth_m'], float)
            valid = np.isfinite(depth) & (depth > 0) & np.asarray(view.get('valid_depth', True), bool)
            encoded = np.zeros(depth.shape, dtype=np.uint8)
            encoded[valid] = np.clip(np.rint(depth[valid] / 3. * 254) + 1, 1, 255).astype(np.uint8)
            content.extend(image_content(encoded, modality='depth', encoding='fixed_linear_grayscale',
                zero='invalid_depth', depth_m_per_step=3. / 254, depth_m_at_value_1=0.,
                maximum_display_depth_m=3., **common))
    return content


def reference_content(reference, *, modalities=('rgb',), current_capture=None, include_initial=False,
                      subject_crops=False, labelled_only=False):
    """Show one labelled reference frame per capture/camera/pixel scope."""
    from .visual_identity import mask_box

    frames = {}
    initial = reference if include_initial and (reference or {}).get('views') else None
    if initial is not None:
        for camera, view in initial['views'].items():
            stamp = hashlib.sha256(np.asarray(view['rgb']).tobytes()).hexdigest()
            key = (initial.get('observation_id'), initial.get('generation'), initial.get('time'), camera, stamp)
            frames[key] = {'capture': {**initial, 'views': {camera: view}},
                'camera': camera, 'boxes': {}, 'masks': {}, 'instances': []}
    for identifier, stored in (reference or {}).get('identity_references', {}).items():
        primary_camera = stored['camera_id']
        views = stored.get('views') or {primary_camera: {'rgb': stored['rgb']}}
        for camera, view in views.items():
            same_initial = (initial is not None and camera in initial['views']
                and stored.get('observation_id') == initial.get('observation_id')
                and stored.get('generation') == initial.get('generation'))
            frame_capture = stored
            if same_initial:
                frame_capture = initial
                view = {**view, **initial['views'][camera]}
            mask = view.get('mask')
            box = mask_box(mask) if mask is not None and np.any(mask) else view.get('bbox',
                stored.get('bbox') if camera == primary_camera else None)
            if labelled_only and box is None:
                continue
            stamp = hashlib.sha256(np.asarray(view['rgb']).tobytes()).hexdigest()
            key = (frame_capture.get('observation_id'), frame_capture.get('generation'), frame_capture.get('time'), camera, stamp)
            if key not in frames:
                frames[key] = {'capture': {**frame_capture, 'views': {camera: view}},
                               'camera': camera, 'boxes': {}, 'masks': {}, 'instances': []}
            frame = frames[key]
            if box is not None:
                frame['boxes'][identifier] = box
                frame['instances'].append(identifier)
            if mask is not None:
                frame['masks'][identifier] = mask
    content = []
    for frame in frames.values():
        camera = frame['camera']
        stored = frame['capture']
        same_capture = (current_capture is not None and stored.get('observation_id') is not None
            and stored.get('observation_id') == current_capture.get('observation_id')
            and stored.get('generation') == current_capture.get('generation'))
        role = 'same_capture_reference' if same_capture else 'dated_reference'
        content.append({'type': 'input_text', 'text': json.dumps({
            'reference_instance_ids': frame['instances'], 'reference_camera_id': camera,
            'scope': 'Each labelled box identifies a reference instance.', 'temporal_relation': role})})
        content.extend(capture_content(frame['capture'], modalities=modalities,
            boxes={camera: frame['boxes']}, masks={camera: frame['masks']}, role=role,
            subject_crops=subject_crops))
    if not frames:
        content.extend(capture_content(reference or {}, modalities=('rgb',), role='dated_reference'))
    return content
