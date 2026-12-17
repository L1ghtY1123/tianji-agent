"""Build the Tianji Agent source bundle without local runs, credentials or build output."""
import os
import tarfile
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = {".git", ".venv", ".ruff_cache", ".pytest_cache", ".web-node_modules",
                 "__pycache__", "node_modules", "data"}
GENERATED_PATHS = {Path("web/dist"), Path("build"), Path("dist")}


def source_files(root):
    for directory, names, files in os.walk(root):
        folder = Path(directory)
        relative = folder.relative_to(root)
        names[:] = sorted(name for name in names if name not in EXCLUDED_DIRS
                          and not name.endswith(".egg-info") and relative / name not in GENERATED_PATHS
                          and not (folder / name).is_symlink())
        for name in sorted(files):
            path = folder / name
            if (path.is_symlink() or not path.is_file() or name == "deploy-bundle.tar.gz"
                    or (name.startswith(".env") and name != ".env.example")
                    or path.suffix in {".log", ".pyc", ".tmp"}):
                continue
            yield path


def executable_scripts(member):
    if member.name.endswith(".sh"):
        member.mode = 0o755
    return member


def build_bundle(root, target):
    root, target = Path(root).resolve(), Path(target).resolve()
    with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with tarfile.open(temporary, "w:gz") as archive:
            for path in source_files(root):
                if path != target:
                    archive.add(path, arcname=path.relative_to(root).as_posix(), filter=executable_scripts)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    print(build_bundle(ROOT, ROOT / "deploy-bundle.tar.gz"))

