"""Fetch only the G1 LAFAN1 clips, robot description and training ground."""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

DATASET = "lvhaidong/LAFAN1_Retargeting_Dataset"
REVISION = "ce1572906efe6157840e8474d5a0d7aa87481e74"
HF = "https://huggingface.co"
GROUND = (
    "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
    "Assets/Isaac/6.2/Isaac/IsaacLab/Environments/Grid/default_ground_plane_checker_v1"
)


def download(job):
    url, path = job
    if path.is_file() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--connect-timeout", "15", url, "-o", str(partial)],
        check=True,
    )
    partial.replace(path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        required=True,
                        help="Explicit private asset directory")
    parser.add_argument("--robot", choices=["g1"], default="g1", help="Only the pinned G1 source is authorized")
    parser.add_argument("--verify-only", action="store_true", help="Verify existing CSVs against the pinned remote tree; download nothing")
    return parser.parse_args(argv)


def build_jobs(files, data_root):
    clips = [p for p in files if p.parent.as_posix() == "g1" and p.suffix == ".csv"]
    if len(clips) != 40:
        raise RuntimeError(f"Expected 40 G1 LAFAN1 clips, found {len(clips)}")
    jobs = [(f"{HF}/datasets/{DATASET}/resolve/{REVISION}/{p}", data_root / "lafan1_g1" / p.name) for p in clips]
    for path in files:
        rel = path.parts
        if rel[:2] == ("robot_description", "g1"):
            jobs.append((f"{HF}/datasets/{DATASET}/resolve/{REVISION}/{path}", data_root.joinpath("g1_description", *rel[2:])))
    for path in ("default_ground_plane.usda", "Materials/Textures/default_ground_plane_albedo.png",
                 "Materials/Textures/default_ground_plane_roughness.png"):
        jobs.append((f"{GROUND}/{path}", data_root / "ground" / path))
    return jobs


def verify_sources(entries, data_root):
    """Verify existing G1 CSV bytes against the pinned remote tree, without download."""
    import hashlib
    expected={Path(item["path"]).name:item for item in entries
              if item["path"].startswith("g1/") and item["path"].endswith(".csv")}
    actual={p.name:p for p in (Path(data_root)/"lafan1_g1").glob("*.csv")}
    if not expected or set(actual)!=set(expected):
        raise ValueError("Local CSV catalog differs from pinned remote revision")
    manifest={}
    for name, path in sorted(actual.items()):
        payload=path.read_bytes()
        record=expected[name]
        sha256=hashlib.sha256(payload).hexdigest()
        blob=hashlib.sha1(b"blob "+str(len(payload)).encode()+b"\0"+payload).hexdigest()
        remote_digest=record.get("lfs",{}).get("oid",record["oid"])
        observed=sha256 if record.get("lfs") else blob
        if len(payload)!=record["size"] or observed!=remote_digest:
            raise ValueError(f"Source content differs from pinned revision: {name}")
        manifest[name]={"sha256":sha256,"git_blob":record["oid"],"size":len(payload)}
    return {"dataset":DATASET,"revision":REVISION,"verified_clips":len(manifest),
            "files":manifest,"manifest_sha256":hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()}

def main(argv=None):
    args = parse_args(argv)
    if args.verify_only:
        with urlopen(f"{HF}/api/datasets/{DATASET}/tree/{REVISION}/g1?recursive=false&expand=false", timeout=30) as response:
            entries = json.load(response)
        if len(entries) != 40:
            raise ValueError("Expected 40 pinned G1 source files")
        print(json.dumps(verify_sources(entries, args.data_root), indent=2))
        return
    with urlopen(f"{HF}/api/datasets/{DATASET}/revision/{REVISION}", timeout=30) as response:
        files = [PurePosixPath(item["rfilename"]) for item in json.load(response)["siblings"]]
    jobs = build_jobs(files, args.data_root)
    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(download, jobs))
    print("Downloaded 40 G1 LAFAN1 clips and robot/ground assets.")


if __name__ == "__main__":
    main()
