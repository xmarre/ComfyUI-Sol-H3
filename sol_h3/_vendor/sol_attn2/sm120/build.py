# Sol-H3 modification: native digests cover mapped routing and Q-only preparation.
"""CUDA-only build with an atomic, process-safe cache on Linux."""
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parent
NATIVE = {
    "core.cu": "31981fa21d6437190140ed6afbad25cb990048327e81985ca727a099cf7e2743",
    "dense_core.cu": "d34bf495b3f29ff52c4333a517e620f68c0fd2d57d0230585d0513651b8bedfe",
    "fragments.cuh": "c2e0a248515acfa91f94e448ee6da2b6646033073480ad4d37ee53f8a0dbed5b",
    "mma.cuh": "19d1dfba6eaa0bb83fec8bcd07170c76fc06f861056e5999824fa117cbe06643",
    "packing.cuh": "b9f2cf0645bdf350888419727d0089bf58bb3c389b8c18df63b5de9653a4320c",
    "prep.cu": "4c707de4386ebbe73c31643c134f1c59dcbdeaa4ec2866cdff6856ff038931a3",
}


def verify():
    for name, expected in NATIVE.items():
        if hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Full4 SM120a source mismatch in {name}")


def compile_binary(source, dest, compiler):
    args = [compiler, "-std=c++17", "-gencode=arch=compute_120a,code=sm_120a", "-O3", "-lineinfo",
            "--shared", "-Xcompiler=-fPIC", "--ptxas-options=-v", "-I", str(SOURCE),
            str(source), "-o", str(dest)]
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode:
        raise RuntimeError(f"nvcc failed for {source.name} with exit {proc.returncode}\n{proc.stdout}")
    return proc.stdout, args


@lru_cache(maxsize=3)
def resolve(name):
    """Compile once for a specific nvcc, source set and build configuration."""
    import fcntl

    if name not in ("prep", "core", "dense_core"):
        raise ValueError(name)
    verify()
    from ....cuda_toolkit import find_nvcc
    compiler = find_nvcc()
    if compiler is None:
        raise RuntimeError("Sol-Attn2 CUDA compiler disappeared before build")
    digest = hashlib.sha256(subprocess.check_output([compiler, "--version"]))
    digest.update(os.fsencode(compiler))
    digest.update(Path(__file__).read_bytes())
    for key, value in sorted(NATIVE.items()):
        digest.update((key + value).encode())
    root = Path(os.environ.get("TORCH_EXTENSIONS_DIR") or Path.home() / ".cache/torch_extensions")
    folder = root / ("sol120_" + digest.hexdigest()[:24])
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / (name + ".so")
    with (folder / "compile.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            return path, "", []
        with TemporaryDirectory(dir=folder) as tmp:
            temp = Path(tmp) / path.name
            log, command = compile_binary(SOURCE / (name + ".cu"), temp, compiler)
            temp.replace(path)
    return path, log, command
