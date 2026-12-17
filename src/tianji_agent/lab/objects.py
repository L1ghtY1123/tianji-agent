"""Read a single experiment's committed instance database for replay."""
import base64
import json
import sqlite3
from contextlib import closing, contextmanager
from io import BytesIO

import numpy as np
from PIL import Image

from ..perception.instances.observation_labels import outline_masks

from ..memory.database import ObjectDatabase


@contextmanager
def archive_database(store, instance_directory, run_id):
    with store.read_archive(run_id):
        directory = instance_directory.resolve() / run_id
        path = directory / 'object-memory.sqlite3'
        if directory.is_symlink() or path.is_symlink() or not path.is_file():
            yield None
            return
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            db.execute('BEGIN')
            yield db


def read_archive_objects(store, instance_directory, run_id, entity_id):
    with archive_database(store, instance_directory, run_id) as db:
        if db is None:
            if entity_id is None:
                return {'run_id': run_id, 'available': False, 'objects': []}
            raise FileNotFoundError('experiment_object_database_unavailable')
        if entity_id is None:
            rows = db.execute('''SELECT e.id, e.state_json, COUNT(h.sequence) AS event_count
                                 FROM entities e LEFT JOIN history h ON h.entity_id = e.id
                                 GROUP BY e.id ORDER BY e.id''')
            objects = []
            for row in rows:
                state = json.loads(row['state_json'])
                objects.append({key: state[key] for key in ('color', 'kind', 'description', 'name',
                                'status', 'visibility', 'transport_status') if key in state} |
                               {'id': str(row['id']), 'event_count': row['event_count']})
            return {'run_id': run_id, 'available': True, 'objects': objects}

        entity = ObjectDatabase._entity(db, entity_id)
        history = [{'sequence': row['sequence'], 'event_key': row['event_key'],
                    'kind': row['kind'], 'recorded_at': row['recorded_at'], **ObjectDatabase.history_payload(db, entity_id, row['payload_json'])}
                   for row in db.execute('SELECT * FROM history WHERE entity_id = ? ORDER BY sequence', (entity_id,))]
        # Raw camera images and compressed masks stay out of a metadata read.
        has_masks = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='instance_masks'").fetchone()
        captures = [{'observation_id': row['observation_id'], **json.loads(row['metadata_json'])}
                    for row in db.execute('''SELECT observation_id, metadata_json FROM instance_masks
                        JOIN captures USING(observation_id) WHERE entity_id = ? ORDER BY observation_id''',
                        (entity_id,))] if has_masks else []
        return {'run_id': run_id, 'id': entity_id, 'initial': json.loads(entity['initial_json']),
                'current': json.loads(entity['state_json']), 'history': history, 'captures': captures}


def read_object_capture(store, instance_directory, run_id, entity_id, observation_id):
    with archive_database(store, instance_directory, run_id) as db:
        if db is None:
            raise FileNotFoundError('experiment_object_database_unavailable')
        ObjectDatabase._entity(db, entity_id)
        row = db.execute('''SELECT rgb_npz, masks_npz FROM instance_masks JOIN captures USING(observation_id)
                            WHERE entity_id = ? AND observation_id = ?''', (entity_id, observation_id)).fetchone()
        if row is None:
            raise FileNotFoundError('experiment_instance_observation_not_found')
    images = []
    with np.load(BytesIO(row['rgb_npz']), allow_pickle=False) as rgb, np.load(
            BytesIO(row['masks_npz']), allow_pickle=False) as masks:
        for camera in sorted(masks.files):
            image = Image.fromarray(outline_masks(rgb[camera], [masks[camera]]))
            image.thumbnail((640, 480))
            encoded = BytesIO()
            image.save(encoded, 'JPEG', quality=85)
            images.append({'camera_id': camera, 'image': 'data:image/jpeg;base64,' +
                           base64.b64encode(encoded.getvalue()).decode('ascii')})
    return {'run_id': run_id, 'entity_id': entity_id, 'observation_id': observation_id, 'views': images}
