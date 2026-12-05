"""Export the committed installable package declared by pyproject, with SHA256 checksums."""

import argparse
import hashlib
import io
import json
import subprocess
import tarfile
import tomllib
from fnmatch import fnmatchcase
from pathlib import Path

from supermimic.runtime.paths import project_root


def package_paths(metadata, paths):
    """Select tracked modules and declared package data, using setuptools discovery rules."""
    config = metadata["tool"]["setuptools"]
    discovery = config["packages"]["find"]
    roots = discovery.get("where", ["."])
    include, exclude = discovery.get("include", ["*"]), discovery.get("exclude", [])
    names = set(paths)
    result = {"pyproject.toml"}
    for root in roots:
        base = Path(root)
        if base.is_absolute() or ".." in base.parts:
            raise ValueError("Package discovery must stay within the repository")
        for name in names:
            path = Path(name)
            if not path.is_relative_to(base):
                continue
            relative = path.relative_to(base)
            package = ".".join(relative.parent.parts)
            if not package or not any(fnmatchcase(package, rule) for rule in include):
                continue
            if any(fnmatchcase(package, rule) for rule in exclude):
                continue
            if not discovery.get("namespaces", True) and str(path.parent / "__init__.py") not in names:
                continue
            if path.suffix == ".py":
                result.add(name)
            for owner, patterns in config.get("package-data", {}).items():
                owner_path = Path(*owner.split(".")) if owner != "*" else relative.parent
                if relative.is_relative_to(owner_path):
                    resource = relative.relative_to(owner_path).as_posix()
                    if any(fnmatchcase(resource, pattern) for pattern in patterns):
                        result.add(name)
    return sorted(result)


def validate_publication_file(name, *, size, mode="100644"):
    """Reject generated/private artifacts even when a metadata pattern would include them."""
    path = Path(name)
    forbidden = {
        ".pt",
        ".pth",
        ".ckpt",
        ".onnx",
        ".pem",
        ".key",
        ".npz",
        ".npy",
        ".stl",
        ".usd",
        ".usda",
        ".usdc",
        ".urdf",
        ".log",
        ".pyc",
        ".pyo",
        ".tar",
        ".gz",
        ".zip",
    }
    if (
        path.is_absolute()
        or ".." in path.parts
        or path.suffix.lower() in forbidden
        or path.name.startswith(".env")
        or path.name.endswith(".local.json")
        or {"logs", "private-inputs", "private-config", "__pycache__", ".venv"} & set(path.parts)
    ):
        raise ValueError(f"Generated or sensitive file tracked: {name}")
    if mode not in {"100644", "100755"}:
        raise ValueError(f"Publication requires a regular file: {name}")
    if size > 5 * 1024 * 1024:
        raise ValueError(f"Large artifact tracked: {name}")


def export_release(repo, output, revision="HEAD"):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    revision = git("rev-parse", "--verify", revision + "^{commit}").decode().strip()

    metadata = tomllib.loads(git("show", revision + ":pyproject.toml").decode())
    entries = {}
    for entry in git("ls-tree", "-rz", revision).split(b"\0"):
        if entry:
            details, name = entry.decode().split("\t", 1)
            mode, kind, oid = details.split()
            entries[name] = (mode, kind, oid)
    paths = package_paths(metadata, entries)
    for name in paths:
        mode, kind, oid = entries[name]
        if kind != "blob":
            raise ValueError(f"Publication requires a blob: {name}")
        validate_publication_file(name, size=int(git("cat-file", "-s", oid)), mode=mode)

    files = {}
    manifest = {"source_revision": revision, "files": files}
    # Exclusive creation prevents replacing an archive used by a running job.
    with (
        open(output, "xb") as handle,
        tarfile.open(fileobj=handle, mode="w") as archive,
    ):
        for name in paths:
            data = git("show", revision + ":" + name)
            files[name] = hashlib.sha256(data).hexdigest()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        data = (json.dumps(manifest, indent=2) + "\n").encode()
        info = tarfile.TarInfo("release-manifest.json")
        info.size = len(data)
        archive.addfile(info, io.BytesIO(data))
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", default="HEAD")
    args = parser.parse_args(argv)
    result = export_release(project_root(), args.output, args.revision)
    print(
        json.dumps(
            {
                "source_revision": result["source_revision"],
                "files": len(result["files"]),
            }
        )
    )
