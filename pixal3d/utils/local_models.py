# File: pixal3d/utils/local_models.py
"""
Resolve model weights that ship with the installer instead of coming from a
gated HuggingFace repo, and MoGe-2's checkpoint wherever install.py (or an
older install) put it.

`briaai/RMBG-2.0` and `facebook/dinov3-*` both require accepting a license
before they can be downloaded, which breaks an unattended install. install.py
mirrors them as plain zips into `MODELS/<name>/`, and the loaders below fall
back to the original repo id only when that folder is absent.
"""
import glob
import os
from typing import Optional, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# MoGe-2 ViT-L, the camera of a single picture: its one file, model.pt, from Microsoft's repository at this commit
# (weights under CC BY-NC-SA 4.0, see its model card). install.py downloads it into the HuggingFace cache as
# huggingface_hub lays out a download of that commit and checks its SHA-256 (HuggingFace's LFS id at that commit).
# Standard library only: install.py loads this file before any package is installed.
MOGE_REPO = "microsoft/moge-2-vitl"
MOGE_REVISION = "5d29d9b5bfe84bf9bb6426e0222894818865d5a8"
MOGE_FILE = "model.pt"
MOGE_SIZE = 1_305_030_700
MOGE_SHA256 = "3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5"
# The repository it was downloaded from before it moved to Microsoft's account, which holds no weights any more. An
# install made then has the same file (the same SHA-256) in its cache, and it is used where it lies.
MOGE_OLD_REPO = "Ruicheng/moge-2-vitl"


def hf_hub_cache() -> str:
    """The HuggingFace cache folder huggingface_hub uses: HF_HUB_CACHE, else HF_HOME/hub, else its default."""
    if os.environ.get("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def _repo_folder(hub: str, repo_id: str) -> str:
    return os.path.join(hub, "models--" + repo_id.replace("/", "--"))


def moge_pinned_path(hub: str) -> str:
    """Where install.py puts MoGe-2's model.pt in the HuggingFace cache `hub`."""
    return os.path.join(_repo_folder(hub, MOGE_REPO), "snapshots", MOGE_REVISION, MOGE_FILE)


def moge_checkpoint(hub: Optional[str] = None) -> Optional[str]:
    """MoGe-2's model.pt in the HuggingFace cache `hub` (hf_hub_cache() when None) at its size: the pinned one, else
    one an older install downloaded from MOGE_OLD_REPO (refs/main's snapshot, then any snapshot that holds it: a
    later huggingface_hub run may have moved refs/main to that repository's commit without weights). None when
    neither is there."""
    hub = hub or hf_hub_cache()
    old = _repo_folder(hub, MOGE_OLD_REPO)
    try:
        with open(os.path.join(old, "refs", "main"), encoding="utf-8") as f:
            commit = f.read().strip()
    except OSError:
        commit = ""
    candidates = [moge_pinned_path(hub)]
    if commit:
        candidates.append(os.path.join(old, "snapshots", commit, MOGE_FILE))
    candidates += sorted(glob.glob(os.path.join(glob.escape(old), "snapshots", "*", MOGE_FILE)), reverse=True)
    for path in candidates:
        try:
            if os.stat(path).st_size == MOGE_SIZE:
                return path
        except OSError:
            pass
    return None


def resolve_local_model(model_name: str, folder: str) -> Tuple[str, bool]:
    """Return (path_or_repo_id, is_local) for a bundled model folder.

    Looks for `MODELS/<folder>/config.json` relative to the current working
    directory first, then relative to this file, so it works whether the app is
    launched from the repo root or from somewhere else.
    """
    candidates = [
        os.path.join(os.getcwd(), "MODELS", folder),
        os.path.join(_REPO_ROOT, "MODELS", folder),
    ]

    for path in candidates:
        if os.path.exists(os.path.join(path, "config.json")):
            print(f"[INFO] Local {folder} found. Loading from: {path}")
            return path, True

    print(f"[INFO] Local {folder} NOT found. Attempting download/access: {model_name}")
    return model_name, False
