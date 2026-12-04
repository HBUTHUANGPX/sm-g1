"""Run the source gate on a checkout built exclusively from the current Git index."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    required_sources = ["mimic_baseline/tests/g1/*.py",
                        "mimic_baseline/source/mimic_baseline/mimic_baseline/tasks/supermimic/*.py"]
    # Deliberately include ignored Python files. The project's deny-by-default
    # ignore rules can otherwise hide both a new implementation and its tests.
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--", *required_sources], cwd=root, text=True,
    )
    if untracked:
        raise SystemExit("Source or tests missing from the Git index:\n" + untracked)
    tree = subprocess.check_output(["git", "write-tree"], cwd=root, text=True).strip()
    with tempfile.TemporaryDirectory() as directory:
        checkout = Path(directory) / "checkout"
        # The local clone includes the just-written tree and frozen parity revision.
        subprocess.run(["git", "clone", "--local", "--no-checkout", str(root), str(checkout)], check=True)
        subprocess.run(["git", "read-tree", "--reset", "-u", tree], cwd=checkout, check=True)
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        for args in ([".github/check_repository.py"], ["-m", "pytest", "mimic_baseline/tests/g1", "-q"]):
            subprocess.run([sys.executable, *args], cwd=checkout, env=env, check=True)


if __name__ == "__main__":
    main()
