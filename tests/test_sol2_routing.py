"""Compile the kernel's own rank and quota functions with the host compiler."""
import ctypes
from pathlib import Path
import random
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("c++"), reason="requires Linux C++")
def test_native_routing_matches_stable_sort(tmp_path):
    header = Path(__file__).resolve().parents[1] / "sol_h3/_vendor/sol_attn2/sm120"
    lib = tmp_path / "rank.so"
    subprocess.run(["c++", "-std=c++17", "-O2", "-fPIC", "-shared", "-I", str(header),
                    "-x", "c++", "-", "-o", str(lib)], input="""
        #include "routing.cuh"
        extern "C" void run(const float *s,const int *h,int first,int end,int pct,int *out) {
            int need=sol120::minimum_blocks(first,end,pct);
            for (int j=first;j<end;++j) need-=h[j];
            for (int i=0;i<128;++i)
                out[i]=i<end && (h[i] || sol120::promote(s,h,i,first,end,need));
        }
    """, text=True, check=True)
    run = ctypes.CDLL(str(lib)).run
    ints, floats = ctypes.c_int * 128, ctypes.c_float * 128
    run.argtypes = [floats, ints, ctypes.c_int, ctypes.c_int, ctypes.c_int, ints]
    run.restype = None
    rng = random.Random(901)
    for end in range(1, 129):
        for first in (0, end // 2, end - 1, end + 32):
            for pct in (0, 1, 20, 33, 99, 100):
                scores = floats(*(rng.randrange(-5, 6) for _ in range(128)))
                hits = ints(*(int(i < first or rng.random() < 0.12) for i in range(128)))
                out = ints()
                run(scores, hits, first, end, pct, out)
                expected = {i for i in range(end) if hits[i]}
                missing = [i for i in range(first, end) if not hits[i]]
                quota = (max(0, end - first) * pct + 99) // 100
                count = max(0, quota - (end - first - len(missing)))
                expected.update(sorted(missing, key=lambda i: -scores[i])[:count])
                assert {i for i in range(128) if out[i]} == expected
