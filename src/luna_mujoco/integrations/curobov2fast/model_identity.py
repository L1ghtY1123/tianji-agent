"""Version 1 public kinematic identity, independent of display mesh filenames."""
import hashlib
import json
import xml.etree.ElementTree as ET
from functools import lru_cache


@lru_cache(maxsize=8)
def kinematics_sha256(urdf_path):
    joints = []
    for joint in ET.parse(urdf_path).getroot().findall('joint'):
        if joint.get('name', '').endswith('_camera_optical_frame_joint'):
            continue
        fields = {}
        for tag in ('parent', 'child', 'origin', 'axis', 'limit', 'mimic'):
            element = joint.find(tag)
            if element is not None:
                if tag == 'axis':
                    values = [float(v) for v in element.get('xyz', '').split()]
                    for axis in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                        if len(values) == 3 and all(abs(v - a) <= 1e-6 for v, a in zip(values, axis)):
                            element.set('xyz', ' '.join(str(v) for v in axis))
                            break
                fields[tag] = {key: value if key in ('link', 'joint') else
                               [round(float(v), 10) + 0. for v in value.split()]
                               for key, value in element.attrib.items()}
        joints.append({'name': joint.get('name'), 'type': joint.get('type'), **fields})
    encoded = json.dumps(sorted(joints, key=lambda j: j['name']), sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()
