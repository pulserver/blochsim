"""Recover exact-version release artifacts from a completed Wheels run.

Only same-repository, same-workflow, immutable-tag artifacts from successful
build jobs are accepted. Downloaded archives must match their GitHub digest.
This command never publishes or rebuilds anything.
"""

import email
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

REQUIRED = {
    "dist-sdist": ("Source distribution", "blochsim", "sdist"),
    "dist-ubuntu-latest": ("manylinux + musllinux x86_64", "blochsim", "x86_64"),
    "dist-ubuntu-24.04-arm": ("manylinux + musllinux aarch64", "blochsim", "aarch64"),
    "dist-windows-latest": ("Windows AMD64", "blochsim", "win_amd64"),
    **{
        f"cuda-wheel-{cuda}": (
            f"Build blochsim-cuda{cuda} (linux x86_64)",
            f"blochsim-cuda{cuda}",
            "cuda",
        )
        for cuda in (11, 12, 13)
    },
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path]))


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def metadata(data, package, version):
    info = email.message_from_bytes(data)
    require(canonical(info["Name"]) == package, f"Unexpected name: {info['Name']}")
    require(info["Version"] == version, f"Unexpected version: {info['Version']}")


def check_files(directory, package, platform, version):
    files = sorted(directory.iterdir())
    require(files and all(f.is_file() for f in files), f"No flat files in {directory}")
    if platform == "sdist":
        require(
            len(files) == 1 and files[0].name == f"blochsim-{version}.tar.gz",
            f"Unexpected source distribution: {files}",
        )
        with tarfile.open(files[0], "r:gz") as archive:
            members = [
                m
                for m in archive.getmembers()
                if m.name.count("/") == 1
                and m.name.endswith("/PKG-INFO")
                and m.isfile()
            ]
            require(len(members) == 1, "Missing or ambiguous source PKG-INFO")
            metadata(archive.extractfile(members[0]).read(), package, version)
        return
    tags = set()
    for file in files:
        require(file.suffix == ".whl", f"Unexpected file {file}")
        stem = file.stem.split("-")
        require(len(stem) in (5, 6), f"Invalid wheel name {file.name}")
        require(
            canonical(stem[0]) == package and stem[1] == version,
            f"Incorrect wheel name/version: {file.name}",
        )
        plat = stem[-1]
        if platform in ("x86_64", "aarch64"):
            kind = "manylinux" if plat.startswith("manylinux") else "musllinux"
            require(
                plat.startswith(kind) and plat.endswith(platform),
                f"Unexpected platform: {file.name}",
            )
            tags.add(kind)
        elif platform == "win_amd64":
            require(plat == "win_amd64", f"Unexpected Windows wheel {file}")
        else:
            require(
                plat.startswith("manylinux") and plat.endswith("x86_64"),
                f"Unexpected CUDA wheel {file}",
            )
        with zipfile.ZipFile(file) as wheel:
            members = [n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")]
            require(len(members) == 1, f"Missing or ambiguous wheel metadata: {file}")
            metadata(wheel.read(members[0]), package, version)
    require(
        len(files) == (2 if platform in ("x86_64", "aarch64") else 1),
        f"Unexpected wheel count for {directory}: {files}",
    )
    if platform in ("x86_64", "aarch64"):
        require(
            tags == {"manylinux", "musllinux"},
            f"Linux variants missing for {directory}",
        )


def ensure_unpublished(package, version):
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30):
            raise RuntimeError(
                f"{package} {version} already exists on PyPI; use a separate reviewed recovery"
            )
    except urllib.error.HTTPError as error:
        require(error.code == 404, f"PyPI check failed: HTTP {error.code}")


def verify_published_base(output, version):
    """Only resume when PyPI has precisely the original base distributions."""
    expected = {}
    for name, (_, package, _) in REQUIRED.items():
        if package != "blochsim":
            continue
        for file in (output / name).iterdir():
            with file.open("rb") as stream:
                expected[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    with urllib.request.urlopen(
        f"https://pypi.org/pypi/blochsim/{version}/json", timeout=30
    ) as response:
        release = json.load(response)
    require(
        canonical(release["info"]["name"]) == "blochsim"
        and release["info"]["version"] == version,
        "Wrong published base distribution",
    )
    files = release["urls"]
    actual = {file["filename"]: file["digests"]["sha256"] for file in files}
    require(
        len(actual) == len(files)
        and actual == expected
        and not any(file["yanked"] for file in files),
        "Published base file set or digest does not match the original build",
    )
    print(f"Verified already-published base: {len(actual)} exact file digests")


def recover(repo, tag, run_id, output, resume_base=False):
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag), "Invalid release tag")
    require(re.fullmatch(r"[0-9]+", run_id), "Invalid source run ID")
    version = tag[1:]
    sha = git("rev-parse", f"refs/tags/{tag}^{{commit}}")
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", sha, "origin/main"], check=True
    )
    root = f"repos/{repo}/actions"
    workflow = api(f"{root}/workflows/wheels.yml")
    run = api(f"{root}/runs/{run_id}")
    require(run["workflow_id"] == workflow["id"], "Wrong source workflow")
    require(
        run["head_sha"] == sha and run["head_branch"] == tag,
        "Source run is not the exact release tag",
    )
    require(
        run["repository"]["full_name"] == repo
        and run["head_repository"]["full_name"] == repo,
        "Wrong source repository",
    )
    require(
        run["event"] in ("push", "workflow_dispatch") and run["status"] == "completed",
        "Source must be a completed tagged release run",
    )
    jobs = api(f"{root}/runs/{run_id}/jobs?filter=all&per_page=100")
    require(jobs["total_count"] <= 100, "Unexpected number of jobs; inspect manually")
    latest = {}
    for job in sorted(jobs["jobs"], key=lambda j: j["id"]):
        latest[job["name"]] = job["conclusion"]
    for job_name, _, _ in REQUIRED.values():
        require(
            latest.get(job_name) == "success",
            f"Required build did not succeed: {job_name}",
        )
    artifacts = api(f"{root}/runs/{run_id}/artifacts?per_page=100")
    require(artifacts["total_count"] <= 100, "Unexpected number of artifacts")
    for package in sorted({p for _, p, _ in REQUIRED.values()}):
        if package != "blochsim" or not resume_base:
            ensure_unpublished(package, version)
    output.mkdir()
    for name, (_, package, platform) in REQUIRED.items():
        matches = [a for a in artifacts["artifacts"] if a["name"] == name]
        require(len(matches) == 1, f"Missing or duplicate artifact: {name}")
        artifact = matches[0]
        require(not artifact["expired"], f"Expired artifact: {name}")
        require(
            artifact["workflow_run"]["id"] == int(run_id)
            and artifact["workflow_run"]["head_sha"] == sha,
            f"Wrong artifact lineage: {name}",
        )
        digest = artifact.get("digest", "")
        require(re.fullmatch(r"sha256:[0-9a-f]{64}", digest), f"Missing SHA256: {name}")
        archive = output / f"{name}.zip"
        with archive.open("wb") as stream:
            subprocess.run(
                ["gh", "api", f"{root}/artifacts/{artifact['id']}/zip"],
                stdout=stream,
                check=True,
            )
        with archive.open("rb") as file:
            actual_digest = "sha256:" + hashlib.file_digest(file, "sha256").hexdigest()
        require(actual_digest == digest, f"Artifact digest mismatch: {name}")
        directory = output / name
        directory.mkdir()
        with zipfile.ZipFile(archive) as zipped:
            for member in zipped.infolist():
                require(
                    not member.is_dir()
                    and Path(member.filename).name == member.filename
                    and "/" not in member.filename
                    and "\\" not in member.filename
                    and member.filename not in (".", ".."),
                    f"Unexpected archive path: {member.filename}",
                )
                destination = directory / member.filename
                with destination.open("xb") as file:
                    file.write(zipped.read(member))
        archive.unlink()
        check_files(directory, package, platform, version)
        print(f"Verified {name}: artifact {artifact['id']} {digest}", flush=True)
    if resume_base:
        verify_published_base(output, version)
    print(f"Verified release {tag} at {sha} from run {run_id}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        out.write(f"sha={sha}\n")
        out.write(f"base_already_published={str(resume_base).lower()}\n")


if __name__ == "__main__":
    require(os.environ["GITHUB_REF"] == "refs/heads/main", "Recovery must run on main")
    recover(
        os.environ["GITHUB_REPOSITORY"],
        sys.argv[1],
        sys.argv[2],
        Path("recovered"),
        os.environ.get("RECOVER_RESUME_BASE") == "true",
    )
