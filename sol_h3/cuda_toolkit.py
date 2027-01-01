"""Locate the CUDA compiler without changing the ComfyUI process environment."""
from importlib.metadata import distribution, PackageNotFoundError
import os
from pathlib import Path
import shutil
import sys


def _roots():
    for key in ("CUDA_HOME", "CUDA_PATH"):
        if os.environ.get(key):
            yield Path(os.environ[key])
    yield Path(sys.prefix)
    yield Path("/usr/local/cuda")
    try:
        package = distribution("nvidia-cuda-nvcc")
    except PackageNotFoundError:
        pass
    else:
        yield Path(package.locate_file("nvidia/cu13"))
    # WSL installations can have a versioned toolkit without the cuda symlink.
    for major in (13, 12):
        for root in sorted(Path("/usr/local").glob(f"cuda-{major}.*"), reverse=True):
            minor = root.name.partition(".")[2]
            if minor.isdigit() and (major == 13 or int(minor) >= 8):
                yield root


def find_nvcc():
    path = shutil.which("nvcc")
    if path:
        return os.path.abspath(path)
    for root in _roots():
        candidate = root / "bin" / "nvcc"
        if root.is_absolute() and candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None
