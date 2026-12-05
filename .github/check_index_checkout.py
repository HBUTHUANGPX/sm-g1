"""Run the source gate on a checkout built exclusively from the current Git index."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import venv
import site as site_module


def main():
    root = Path(__file__).resolve().parents[1]
    required_sources = ["tests/*.py", "src/supermimic/*.py"]
    # Deliberately include ignored Python files. The project's deny-by-default
    # ignore rules can otherwise hide both a new implementation and its tests.
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--", *required_sources],
        cwd=root,
        text=True,
    )
    if untracked:
        raise SystemExit("Source or tests missing from the Git index:\n" + untracked)
    tree = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
    dependency_sites = site_module.getsitepackages()
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory) / "checkout"
        # The local clone includes the just-written tree and frozen parity revision.
        subprocess.run(["git", "clone", "--local", "--no-checkout", str(root), str(checkout)], check=True)
        subprocess.run(["git", "read-tree", "--reset", "-u", tree], cwd=checkout, check=True)
        environment = Path(directory) / "venv"
        # A separate interpreter installs only the staged package ahead of pinned dependencies.
        venv.EnvBuilder(with_pip=False, system_site_packages=False).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        site = subprocess.check_output(
            [str(python), "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True,
        ).strip()
        # Inherit the approved runtime's dependency directories, never its editable
        # source registration. This also works when the parent is itself a venv.
        (Path(site) / "approved_dependencies.pth").write_text(
            "\n".join(dependency_sites) + "\n",
            encoding="utf-8",
        )
        env = dict(os.environ)
        env["PYTHONPATH"] = env.get("SUPERMIMIC_BUILD_TOOLS", "")
        subprocess.run(
            [
                str(python),
                "-m",
                "pip",
                "install",
                "--no-build-isolation",
                "--no-deps",
                "--target",
                site,
                ".",
            ],
            cwd=checkout,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                str(python),
                "-c",
                "import hashlib, pathlib, supermimic; "
                "root = pathlib.Path(supermimic.__file__).parent; "
                "assert root.is_relative_to(pathlib.Path(" + repr(site) + ")); "
                "assert all((root / name).is_file() for name in ('LICENSE', 'NOTICE')); "
                "assert hashlib.sha256((root / 'licenses/mujoco-warp-Apache-2.0.txt').read_bytes()).hexdigest() == "
                "'58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd'",
            ],
            cwd=directory,
            env=env,
            check=True,
        )
        for args in (
            [".github/check_repository.py"],
            ["-m", "ruff", "check", "src", "tests"],
            ["-m", "pytest", "tests/unit", "tests/robots", "-q"],
        ):
            subprocess.run([str(python), *args], cwd=checkout, env=env, check=True)


if __name__ == "__main__":
    main()
