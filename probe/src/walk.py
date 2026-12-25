"""Walk of live objects: bytes by label, every object counted once, arrays by the buffer they own. Process memory reads."""
import ctypes
import gc
import sys
import types
import numpy as np

SKIP = (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType, types.CodeType, types.MethodType, types.FrameType)


def walk(roots, skip=()):
    """roots: list of (label, object); the first label that reaches an object owns it. Returns {label: [array bytes, other bytes, arrays]}."""
    seen, out = set(id(x) for x in skip), {}
    for lab, ob in roots:
        o = out.setdefault(lab, [0, 0, 0])
        st = [ob]
        while st:
            x = st.pop()
            if id(x) in seen or isinstance(x, SKIP) or x is None:
                continue
            seen.add(id(x))
            if isinstance(x, np.ndarray):
                if isinstance(x.base, np.ndarray):
                    o[1] += sys.getsizeof(x)
                    st.append(x.base)
                    continue
                if x.base is not None:
                    st.append(x.base)
                    if x.nbytes > 4096:
                        o[0] += x.nbytes if id(x.base) not in seen else 0
                    continue
                o[0] += x.nbytes
                o[1] += sys.getsizeof(x) - x.nbytes if x.flags.owndata else sys.getsizeof(x)
                o[2] += 1
                if x.dtype == object:
                    st.extend(x.ravel().tolist())
                continue
            o[1] += sys.getsizeof(x)
            if isinstance(x, (int, float, str, bytes, bool, np.generic)):
                continue
            st.extend(gc.get_referents(x))
    return out


def status(key):
    for ln in open('/proc/self/status'):
        if ln.startswith(key + ':'):
            return int(ln.split()[1]) * 1024


def rss():
    gc.collect()
    ctypes.CDLL('libc.so.6').malloc_trim(0)
    return status('VmRSS')


def reset_peak():
    """peak resident size starts again from the present one."""
    with open('/proc/self/clear_refs', 'w') as f:
        f.write('5')


def peak():
    return status('VmHWM')
