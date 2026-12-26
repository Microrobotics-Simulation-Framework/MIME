import numpy as np
def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)): return plain(x.tolist())
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, float): return float('%.12g' % x)
    return x
