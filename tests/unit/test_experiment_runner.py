import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from supermimic.cli import experiment as runner


@pytest.mark.parametrize("robot", ["g1", "synthetic"])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize(
    "failure",
    [None, "training", "checkpoint", "evaluating", "clip_set", "source_drift"],
)
def test_experiment_gate_and_complete_clip_set(tmp_path, monkeypatch, failure, resume, robot):
    data = tmp_path / "data/lafan1_g1"
    data.mkdir(parents=True)
    inputs = {"robot": robot}
    if robot == "g1":
        raw = np.zeros((2, 36))
        raw[:, 6] = 1
        for i in range(40):
            np.savetxt(data / f"clip{i}.csv", raw, delimiter=",")
        names = [f"clip{i}" for i in range(40)]
    else:
        from supermimic.robots.synthetic import write_inputs

        paths, urdf, _ = write_inputs(data.parent / "synthetic")
        usd = data.parent / "synthetic.usda"
        usd.write_text("#usda 1.0\n")
        inputs.update(motion_file=urdf.parent / "motions.yaml", robot_urdf=urdf, robot_usd=usd)
        names = [path.stem for path in paths]
    source = tmp_path / "source"
    source.mkdir()
    tracked = source / "train.py"
    tracked.write_text("original")
    manifest = {
        "source_revision": "0" * 40,
        "files": {"train.py": hashlib.sha256(tracked.read_bytes()).hexdigest()},
    }
    (source / "release-manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(runner, "PROJECT_ROOT", source)
    resume_args = {}
    if resume:
        checkpoint = tmp_path / "model_1.pt"
        saved = dict(
            format="supermimic-" + robot + "-v1",
            iteration=1,
            config=dict(
                robot_name=robot,
                recovery_enabled=True,
                self_collisions=True,
                actuator_type="delayed_pd",
                max_delay=4,
                num_envs=64,
            ),
            provenance={"backend": "newton"},
        )
        saved.update({k: {"weight": torch.ones(1)} for k in ("wm", "policy", "critic")})
        saved.update(
            {
                k: {"state": {0: {"step": torch.tensor(1.0)}}, "param_groups": [{}]}
                for k in ("opt_wm", "opt_policy", "opt_critic")
            }
        )
        torch.save(saved, checkpoint)
        resume_args["resume"] = checkpoint
    calls = []

    def child(command, **kwargs):
        mode = command[command.index("--mode") + 1]
        calls.append(mode)
        if (mode == "train" and failure == "training") or (mode == "evaluate" and failure == "evaluating"):
            raise subprocess.CalledProcessError(1, command)
        out = Path(command[command.index("--log-dir") + 1])
        out.mkdir()
        if mode == "train":
            if resume:
                assert Path(command[command.index("--resume") + 1]) == checkpoint
            else:
                assert "--resume" not in command
            cfg = dict(
                robot_name=robot,
                recovery_enabled=True,
                self_collisions=True,
                actuator_type="delayed_pd",
                max_delay=4,
                num_envs=64,
            )
            ck = dict(
                iteration=2 if failure == "checkpoint" else 3,
                format="supermimic-" + robot + "-v1",
                config=cfg,
                provenance={"backend": "newton"},
            )
            ck.update({k: {"weight": torch.ones(1)} for k in ("wm", "policy", "critic")})
            torch.save(ck, out / "model_3.pt")
            if failure == "source_drift":
                tracked.write_text("modified")
        else:
            rows = [dict(name=name, completed=False) for name in (names[:-1] if failure == "clip_set" else names)]
            (out / "perclip.json").write_text(json.dumps({"clips": rows}))

    monkeypatch.setattr(runner.subprocess, "run", child)
    if failure:
        with pytest.raises((ValueError, subprocess.CalledProcessError)):
            runner.run_experiment(data.parent, tmp_path / "run", 64, 3, "0" * 40, **inputs, **resume_args)
    else:
        result = runner.run_experiment(data.parent, tmp_path / "run", 64, 3, "0" * 40, **inputs, **resume_args)
        assert result["phase"] == "complete" and result["evaluated_clips"] == len(names) and result["completed_clips"] == 0
    if resume:
        lineage = json.loads((tmp_path / "run/experiment.json").read_text())["resume"]
        assert lineage["iteration"] == 1 and lineage["sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    status = json.loads((tmp_path / "run/status.json").read_text())
    if failure in ("training", "checkpoint"):
        assert calls == ["train"] and status["phase"] == "training_failed"
    elif failure:
        assert status["phase"] == "evaluating_failed"
    tracked.write_text("original")
    with pytest.raises(FileExistsError):
        runner.run_experiment(data.parent, tmp_path / "run", 64, 3, "0" * 40, **inputs, **resume_args)


def test_source_revision_mismatch_is_rejected(tmp_path, monkeypatch):
    (tmp_path / "release-manifest.json").write_text(
        json.dumps({"source_revision": "1" * 40, "files": {"file": "digest"}})
    )
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError, match="revision mismatch"):
        runner.verify_source("0" * 40)


@pytest.mark.skipif(
    shutil.which("git") is None,
    reason="Release creation requires Git; deployed runtime does not",
)
def test_release_export_uses_committed_package_metadata_only(tmp_path):
    import tarfile

    from supermimic.cli import release as exporter

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])

    git("init", "-q")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.invalid")
    (repo / "src/supermimic").mkdir(parents=True)
    metadata = '[tool.setuptools.packages.find]\nwhere = ["src"]\n[tool.setuptools.package-data]\nsupermimic = ["LICENSE"]\n'
    (repo / "pyproject.toml").write_text(metadata)
    (repo / "src/supermimic/__init__.py").write_text("original")
    (repo / "src/supermimic/LICENSE").write_text("attribution")
    (repo / "private.txt").write_text("excluded")
    git("add", ".")
    git("commit", "-qm", "fixture")
    revision = git("rev-parse", "HEAD").decode().strip()
    (repo / "src/supermimic/__init__.py").write_text("uncommitted")
    output = tmp_path / "release.tar"
    manifest = exporter.export_release(repo, output)
    assert manifest["source_revision"] == revision
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {"pyproject.toml", "src/supermimic/__init__.py", "src/supermimic/LICENSE", "release-manifest.json"}
        assert archive.extractfile("src/supermimic/__init__.py").read() == b"original"
    with pytest.raises(FileExistsError):
        exporter.export_release(repo, output)


@pytest.mark.parametrize("fault", ["target", "backend", "recovery", "envs", "nonfinite", "optimizer"])
def test_resume_checkpoint_gate(tmp_path, fault):
    saved = dict(
        format="supermimic-g1-v1",
        iteration=3000,
        config=dict(
            robot_name="g1",
            recovery_enabled=True,
            self_collisions=True,
            actuator_type="delayed_pd",
            max_delay=4,
            num_envs=2560,
        ),
        provenance={"backend": "newton"},
    )
    saved.update({k: {"weight": torch.ones(1)} for k in ("wm", "policy", "critic")})
    saved.update(
        {
            k: {"state": {0: {"step": torch.tensor(1.0)}}, "param_groups": [{}]}
            for k in ("opt_wm", "opt_policy", "opt_critic")
        }
    )
    if fault == "target":
        saved["iteration"] = 20000
    elif fault == "backend":
        saved["provenance"]["backend"] = "ovphysx"
    elif fault == "recovery":
        saved["config"]["recovery_enabled"] = False
    elif fault == "envs":
        saved["config"]["num_envs"] = 64
    elif fault == "nonfinite":
        saved["wm"]["weight"][0] = float("nan")
    elif fault == "optimizer":
        del saved["opt_policy"]
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError):
        runner.resume_metadata(checkpoint, 2560, 20000)


@pytest.mark.skipif(shutil.which("git") is None, reason="Release creation requires Git")
def test_release_contains_original_mujoco_warp_license(tmp_path):
    import tarfile

    from supermimic.cli.release import export_release

    project = Path(__file__).resolve().parents[2]
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy2(project / "pyproject.toml", repo / "pyproject.toml")
    resource = "src/supermimic/licenses/mujoco-warp-Apache-2.0.txt"
    # Copy actual package resources/metadata, so a missing packaging declaration
    # cannot be hidden by a separate test-only release inventory.
    for name in (
        "src/supermimic/__init__.py",
        "src/supermimic/envs/newton_advance.py",
        "src/supermimic/LICENSE",
        "src/supermimic/NOTICE",
        "licenses/mujoco-warp-Apache-2.0.txt",
        resource,
    ):
        source = project / name
        if source.is_file():
            destination = repo / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
    for args in (
        ["init", "-q"],
        ["add", "."],
        ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture"],
    ):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    output = tmp_path / "release.tar"
    manifest = export_release(repo, output)
    expected = "58d1e17ffe5109a7ae296caafcadfdbe6a7d176f0bc4ab01e12a689b0499d8bd"
    assert resource in manifest["files"]
    assert manifest["files"][resource] == expected
    with tarfile.open(output) as archive:
        assert hashlib.sha256(archive.extractfile(resource).read()).hexdigest() == expected
