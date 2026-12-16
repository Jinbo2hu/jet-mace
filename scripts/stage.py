# Author: Jinbo Zhu
# Copyright (c) 2026 Jinbo Zhu
"""Stage pristine sources and patch private copies for the project virtualenv."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def source(variable, repo, revision, dest, offline):
    if os.environ.get(variable):
        return Path(os.environ[variable]).expanduser().resolve()
    if offline:
        raise SystemExit(f"Set {variable} to a clean {repo} source tree ({revision})")
    url = f"https://codeload.github.com/{repo}/tar.gz/{revision}"
    archive = dest.with_suffix(".tar.gz")
    subprocess.run(["curl", "-fsSL", url, "-o", archive], check=True)
    dest.mkdir()
    subprocess.run(["tar", "-xzf", archive, "--strip-components=1", "-C", dest], check=True)
    return dest


def stage(tmp, offline):
    mace = source("MACE_SOURCE", "ACEsuit/mace", "v0.3.16", tmp / "original-mace", offline)
    jet = source("JET_SOURCE", "yanselmo-jk/jet-mlips",
                 "3abfa5a75a24e6c8617113e1e6592b5a7a5f8be0", tmp / "original-jet", offline)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "build", "*.egg-info")
    shutil.copytree(mace / "mace", tmp / "upstream/mace/mace", ignore=ignore)
    shutil.copytree(tmp / "upstream/mace", tmp / "mace")
    for package in ("common", "jet_mace", "jet_mlip"):
        shutil.copytree(jet / package, tmp / "jet" / package, ignore=ignore)
    for folder, patch in [
        ("mace", jet / "patches/mace-torch-0.3.16.patch"),
        ("mace", ROOT / "patches/mace.patch"),
        ("jet", ROOT / "patches/jet.patch"),
    ]:
        subprocess.run(["patch", "-p1", "-f", "-F", "0", "-i", patch],
                       cwd=tmp / folder, check=True)
    for folder in ("upstream/mace", "mace", "jet"):
        target = BUILD / folder
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            target.rename(tmp / ("old-" + folder.replace("/", "-")))
        (tmp / folder).rename(target)


def main():
    if Path(sys.prefix).resolve() != ROOT / ".venv":
        raise SystemExit("Run bash scripts/install.sh to use the project virtualenv")
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as tmp:
        stage(Path(tmp), offline=sys.argv[1] == "1")
    # Put patched packages before installed wheels but after explicit PYTHONPATH
    # entries, so a benchmark subprocess can select build/upstream/mace.
    site = Path(sysconfig.get_path("purelib"))
    suffix = "/" + str(site.relative_to(sys.prefix))
    paths = [str(BUILD / "mace"), str(BUILD / "jet")]
    (site / "jet_mh.pth").write_text(
        f"import sys; i=sys.path.index(sys.prefix + {suffix!r}); "
        f"sys.path[i:i]=[p for p in {paths!r} if p not in sys.path]\n"
    )


if __name__ == "__main__":
    main()
