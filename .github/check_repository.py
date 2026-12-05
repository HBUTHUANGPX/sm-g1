"""Check tracked publication scope against the package metadata and repository roles."""

import subprocess
import tomllib
from pathlib import Path

from supermimic.cli.release import package_paths, validate_publication_file

metadata = tomllib.loads(subprocess.check_output(["git", "show", ":pyproject.toml"]).decode())
entries = {}
for entry in subprocess.check_output(["git", "ls-files", "--stage", "-z"]).split(b"\0"):
    if entry:
        details, name = entry.decode().split("\t", 1)
        mode, oid, stage = details.split()
        if stage != "0":
            raise SystemExit(f"Unmerged publication path: {name}")
        entries[name] = (mode, oid)
package = set(package_paths(metadata, entries))
root_files = {
    ".gitignore", ".gitattributes", ".gitmodules", "AGENTS.md", "README.md",
    "pyproject.toml", "IsaacLab.upstream.md",
}
for name, (mode, oid) in entries.items():
    path = Path(name)
    if name == "IsaacLab" and mode == "160000":
        continue
    if path.parts[0] == "supermimic_g1":
        raise SystemExit(f"Historical implementation must remain in Git history: {name}")
    documented = path.parts[0] in {"docs", ".github", "licenses"}
    test_source = path.parts[0] == "tests" and path.suffix == ".py"
    if name not in root_files and name not in package and not documented and not test_source:
        raise SystemExit(f"Unreviewed publication path: {name}")
    if "data" in path.parts and not (name in package and path.suffix == ".py"):
        raise SystemExit(f"Generated dataset tracked: {name}")
    size = int(subprocess.check_output(["git", "cat-file", "-s", oid]))
    validate_publication_file(name, size=size, mode=mode)
print("Repository hygiene passed")
