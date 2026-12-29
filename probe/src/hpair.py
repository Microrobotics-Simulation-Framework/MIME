import subprocess, sys, numpy as np
R = []
for i, k in enumerate((["order=4"], ["order=2"], ["order=1"])):
    print("=====", k, flush=True); subprocess.run([sys.executable, "-W", "ignore", "run.py", "march", "screw", "h%d.npz" % i, *sys.argv[1:], *k]); R.append(np.load("h%d.npz" % i))
    for n in R[0].files:
        a, b = R[0][n], R[i][n]
        if i and a.dtype.kind == "f" and a.shape == b.shape and a.size and np.abs(a).max() > 0: print(n, "off order 4, share of its largest: %.2e" % (np.abs(a - b).max() / np.abs(a).max()), flush=True)
