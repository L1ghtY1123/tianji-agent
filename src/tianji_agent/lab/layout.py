"""On-disk layout shared by experiment storage, replay and offline encoders."""
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

Folder = Literal['real_robot', 'pink_objects', 'black_cad_objects', 'other']
FOLDERS = {'real_robot': '真机实验', 'pink_objects': '粉色物体实验',
           'black_cad_objects': '黑色CAD物体实验', 'other': '其他实验'}
DELETE_MARKER = ".delete-requested"
RUN_ID = re.compile(r'[a-f0-9]{32}')
TIME_NAME = re.compile(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(?:-\d{2,})?')
LOCAL_TIME = timezone(timedelta(hours=8))
CHINESE = re.compile(r'[\u3400-\u9fff]')


def default_folder(mode):
    return 'real_robot' if mode == 'real' else 'other'


def timestamp_name(created_at):
    stamp = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
    if stamp.tzinfo is None:
        raise ValueError('experiment_creation_time_missing_timezone')
    return stamp.astimezone(LOCAL_TIME).strftime('%Y-%m-%d_%H-%M-%S')


def archive_root(directory):
    parent = Path(directory).parent
    if parent.name in FOLDERS and TIME_NAME.fullmatch(Path(directory).name):
        parent = parent.parent
    return parent.parent if parent.name == '.pending' else parent


def folder_directory(root, folder, *, pending=False):
    if folder not in FOLDERS:
        raise ValueError('invalid_experiment_folder')
    base = root / '.pending' if pending else root
    path = base / folder
    if path.resolve() != path:
        raise ValueError('invalid_experiment_folder_path')
    path.mkdir(parents=True, exist_ok=True)
    return path


def allocate_directory(parent, created_at):
    """Claim a unique timestamp even when two writers enter in the same second."""
    base = timestamp_name(created_at)
    suffix = 1
    while True:
        directory = parent / (base if suffix == 1 else f'{base}-{suffix:02d}')
        try:
            directory.mkdir()
            return directory
        except FileExistsError:
            suffix += 1


def archive_directories(root):
    """Enumerate current and flat legacy archives, excluding private maintenance paths."""
    for base in (root, root / '.pending'):
        if not base.is_dir() or base.is_symlink():
            continue
        for path in base.iterdir():
            if path.is_symlink() or not path.is_dir():
                continue
            if path.name in FOLDERS:
                for record in path.iterdir():
                    if TIME_NAME.fullmatch(record.name) and record.is_dir() and not record.is_symlink():
                        yield record
            elif RUN_ID.fullmatch(path.name):
                yield path


def directory_fields(directory, manifest):
    """Derive public storage fields from the actual directory, including after a restart."""
    root = archive_root(directory)
    parent = directory.parent.name
    folder = parent if parent in FOLDERS and TIME_NAME.fullmatch(directory.name) else default_folder(manifest.get('runtime_mode'))
    name = (manifest.get('name') or '').strip()
    task = (manifest.get('instruction') or '').strip()
    match = re.search(r'(?:^|[。；;\s])任务\s*[：:]\s*(.+)', task, re.DOTALL)
    task_title = (match.group(1) if match else task).strip()
    if name and CHINESE.search(name) and name != task:
        title = name
    elif CHINESE.search(task_title):
        title = task_title
    else:
        title = ' · '.join(filter(None, (FOLDERS[folder], name or task)))
    return {'folder': folder, 'folder_label': FOLDERS[folder], 'directory_name': directory.name,
            'relative_directory': directory.relative_to(root).as_posix(), 'display_name': title,
            'retention': 'pending' if directory.relative_to(root).parts[0] == '.pending' else 'saved'}
