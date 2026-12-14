"""Python binding for the XENO codec (lib/xeno.xl).

xeno_pack keeps, per block of 8 weights, the largest bf16 exponent and each
weight as sign | 3-bit exponent delta | 4-bit mantissa: 9 bits per weight.
It is a *lossy* codec: the error is at most 2^(e-4) where e is the frexp
exponent of the block's largest weight (about 1/8 of the block max), and it is
exact for zeros. inf/nan are rejected by encode().

    from lib import xenopy
    enc = xenopy.encode(weights)          # 9 bits/weight, any length
    back = xenopy.decode(enc, weights.size)
"""
import ctypes
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import xlc  # noqa: E402

N = 32768                 # floats per block (lib/xeno.xl)
ENC_N = (N // 8) * 9      # encoded bytes per block
BITS_PER_WEIGHT = 9

_CACHE = os.path.join(tempfile.gettempdir(), "xenopy")
_LIB = None
_F = ctypes.POINTER(ctypes.c_float)
_U8 = ctypes.POINTER(ctypes.c_uint8)


def _lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
    lib_path = os.path.join(_CACHE, "xeno" + ext)
    if not os.path.exists(lib_path):
        os.makedirs(_CACHE, exist_ok=True)
        code, _manifest, _sources = xlc.compile_path(os.path.join(HERE, "xeno.xl"))
        c_path = os.path.join(_CACHE, "xeno.c")
        with open(c_path, "w", encoding="utf-8") as fh:
            fh.write(code)
        cmd = ["gcc", "-O3", "-mavx2", "-mfma", "-std=c11", "-I", os.path.join(ROOT, "runtime"),
               c_path, "-lm", "-o", lib_path]
        # Windows: export every symbol, static runtime (no MinGW deps on PATH).
        cmd[1:1] = ["-shared", "-static", "-Wl,--export-all-symbols"] if sys.platform == "win32" else ["-shared", "-fPIC"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"gcc failed:\n{r.stderr[-2000:]}")
    lib = ctypes.CDLL(lib_path)
    lib.xl_xeno_pack.argtypes = [_U8, _F]
    lib.xl_xeno_unpack.argtypes = [_F, _U8]
    lib.xl_xeno_pack.restype = None
    lib.xl_xeno_unpack.restype = None
    _LIB = lib
    return lib


def encode(x):
    """Encode a float32 array to bytes (9 bits/weight, padded with zeros)."""
    x = np.asarray(x, dtype=np.float32).ravel()
    if not np.isfinite(x).all():
        raise ValueError("xeno_pack does not support inf/nan weights")
    n = x.size
    chunks = max(1, -(-n // N))
    buf = np.zeros(chunks * N, np.float32)
    buf[:n] = x
    out = np.empty(chunks * ENC_N, np.uint8)
    lib = _lib()
    for c in range(chunks):
        lib.xl_xeno_pack(out[c * ENC_N:].ctypes.data_as(_U8),
                         buf[c * N:].ctypes.data_as(_F))
    return out.tobytes()


def decode(enc, n):
    """Decode `enc` (from encode) back to n float32 values."""
    data = np.frombuffer(enc, np.uint8)
    chunks = data.size // ENC_N
    if chunks * ENC_N != data.size:
        raise ValueError(f"encoded length {data.size} is not a multiple of {ENC_N}")
    if n > chunks * N:
        raise ValueError(f"{n} values do not fit in {chunks} blocks")
    out = np.empty(chunks * N, np.float32)
    lib = _lib()
    for c in range(chunks):
        lib.xl_xeno_unpack(out[c * N:].ctypes.data_as(_F),
                           data[c * ENC_N:].ctypes.data_as(_U8))
    return out[:n].copy()
