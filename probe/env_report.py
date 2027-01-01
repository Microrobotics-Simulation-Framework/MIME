"""The environment an arm ran in, as JSON on stdout: Python, every installed distribution, numpy's and scipy's build
(BLAS and LAPACK), the CPU and the thread variables. Run with the arm's own interpreter, isolated (python -I)."""

import importlib.metadata
import json
import os
import platform
import sys


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def kernels() -> dict:
    """The kernels this machine picks: OpenBLAS's core type for numpy's and scipy's copies, and MKL's auto branch (raw
    value of mkl_cbwr_get_auto_branch; mkl_cbwr.h: 2 AUTO, 3 COMPATIBLE, 10 AVX2, 12 AVX512, 14 AVX512_E1) when the environment has MKL."""
    import ctypes, glob
    found = {}
    for name, symbol in (("numpy", "scipy_openblas_get_corename64_"), ("scipy", "scipy_openblas_get_corename")):
        try:
            module = __import__(name)
            libs = glob.glob(os.path.join(os.path.dirname(module.__file__) + ".libs", "libscipy_openblas*.so"))
            function = getattr(ctypes.CDLL(libs[0]), symbol)
            function.restype = ctypes.c_char_p
            found[f"{name}_openblas_core"] = function().decode()
        except Exception as error:
            found[f"{name}_openblas_core"] = repr(error)
    mkl = glob.glob(os.path.join(sys.prefix, "lib", "libmkl_rt.so*"))
    if mkl:
        try:
            found["mkl_auto_branch_raw"] = ctypes.CDLL(mkl[0]).mkl_cbwr_get_auto_branch()
        except Exception as error:
            found["mkl_auto_branch_raw"] = repr(error)
    try:
        from numpy._core import _multiarray_umath as umath
        found["numpy_dispatch_in_use"] = [f for f in umath.__cpu_dispatch__ if umath.__cpu_features__.get(f)]
    except Exception as error:
        found["numpy_dispatch_in_use"] = repr(error)
    return found


def build_of(module_name: str):
    try:
        module = __import__(module_name)
        return {"version": module.__version__, "config": module.show_config(mode="dicts")}
    except Exception as error:  # a missing module or an old show_config: recorded, not fatal
        return {"error": repr(error)}


report = {
    "python": sys.version,
    "python_version": platform.python_version(),
    "implementation": platform.python_implementation(),
    "platform": platform.platform(),
    "cpu_model": cpu_model(),
    "cpu_count": os.cpu_count(),
    "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                    "NUMEXPR_NUM_THREADS", "MKL_CBWR", "OPENBLAS_CORETYPE")},
    "kernels": kernels(),
    "distributions": sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()),
    "numpy": build_of("numpy"),
    "scipy": build_of("scipy"),
}
json.dump(report, sys.stdout, indent=1, sort_keys=True, default=str)
sys.stdout.write("\n")
