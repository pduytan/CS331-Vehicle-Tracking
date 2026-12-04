"""Sync source to a managed Drive folder, or freeze it for one Colab run.

Windows: python scripts/sync_colab_code.py --destination "G:/My Drive/.../code" --watch
Colab: python .../scripts/sync_colab_code.py --destination /content/.../code --snapshot
Only explicitly listed code/config/docs are copied; dataset, .git and .venv stay local.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "colab_source_manifest.json"
KIND = "cs331-managed-code-v1"
FOLDERS = ("src", "scripts", "configs", "splits", "docs", "notebooks/tracking")
FILES = ("README.md", "AGENTS.md", "review_deepsort.md", "requirements.txt",
         "requirements-metrics.txt", "requirements-ocsort.txt")


def source_files(root):
    """Explicit allowlist avoids uploading weights, images, credentials and outputs."""
    result = {}
    for folder in FOLDERS:
        for path in (root / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo", ".bak", ".tmp") and ".bak_" not in path.name:
                if path.is_symlink() or not path.resolve().is_relative_to(root):
                    raise ValueError(f"Source link outside project: {path}")
                result[path.relative_to(root).as_posix()] = path
    for name in FILES:
        if (root / name).is_file():
            result[name] = root / name
    for name in ("scripts/run_tracking.py", "configs/deepsort.yaml", "requirements.txt"):
        if name not in result:
            raise ValueError(f"Missing source file: {name}")
    return dict(sorted(result.items()))


def safe_target(destination, relative):
    path = destination / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(destination):
        raise ValueError(f"Invalid manifest path: {relative}")
    if path.resolve() == destination:
        raise ValueError("Manifest must reference files")
    return path


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Rename in the same directory so readers never see half-written Python files.
    handle, temp_name = tempfile.mkstemp(prefix=".colab-sync-", dir=path.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def sync_once(source, destination, *, snapshot=False):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if (source == destination or source.is_relative_to(destination)
            or destination.is_relative_to(source)):
        raise ValueError("Source and destination must be separate directory trees")
    if snapshot and destination.exists():
        raise FileExistsError(f"Snapshot already exists: {destination}")
    previous = {}
    marker = destination / MANIFEST
    if destination.exists() and any(destination.iterdir()):
        if not marker.is_file():
            raise ValueError("Destination is not empty or managed; choose a dedicated empty folder")
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous.get("kind") != KIND:
            raise ValueError("Destination belongs to another workflow")
    # Read bytes once; manifest represents exactly the bytes copied.
    paths = source_files(source)
    payloads = {name: path.read_bytes() for name, path in paths.items()}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    source_marker = source / MANIFEST
    if snapshot and source_marker.is_file():
        declared = json.loads(source_marker.read_text(encoding="utf-8"))
        if declared.get("kind") != KIND or declared.get("files") != digests:
            raise ValueError("Drive sync incomplete or outdated; wait for sync and retry with a new run")
    # Fail before writing/deleting when source changes during scan or manifest is unsafe.
    if set(source_files(source)) != set(paths) or any(
        path.read_bytes() != payloads[name] for name, path in paths.items()
    ):
        raise ValueError("Source changed during copy; retry when editing has stopped")
    removed = set(previous.get("files", {})) - set(payloads)
    for name in (*payloads, *removed):
        safe_target(destination, name)
    destination.mkdir(parents=True, exist_ok=True)
    changed = 0
    for name, content in payloads.items():
        target = safe_target(destination, name)
        if not target.is_file() or target.read_bytes() != content:
            write_atomic(target, content)
            changed += 1
    # Only remove files owned by a previous managed manifest; never recursive-delete.
    for name in removed:
        target = safe_target(destination, name)
        if target.is_file():
            target.unlink()
    manifest = {"kind": KIND, "files": digests}
    content = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    if not marker.is_file() or marker.read_bytes() != content:
        write_atomic(marker, content)  # Publish manifest last.
    return changed, len(removed), len(payloads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--destination", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--snapshot", action="store_true")
    args = parser.parse_args()
    print(f"Source: {args.source.resolve()}\nDestination: {args.destination.resolve()}", flush=True)
    try:
        while True:
            try:
                changed, removed, total = sync_once(args.source, args.destination, snapshot=args.snapshot)
                if changed or removed or not args.watch:
                    print(f"Synced {total} files; updated={changed}; removed={removed}", flush=True)
            except (ValueError, OSError) as error:
                if not args.watch:
                    raise
                print(f"Waiting/retrying: {error}", flush=True)
            if not args.watch:
                break
            time.sleep(2)
    except KeyboardInterrupt:
        print("Sync stopped.")


if __name__ == "__main__":
    main()
