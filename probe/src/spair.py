"""python spair.py SCENE common keys -- GUESS keys -- ...: the same soft march several ways on one machine; compared at common times with the LAST run (half steps)"""
import sys, os, subprocess, json, time, numpy as np
a = " ".join("'%s'" % v if "(" in v else v for v in sys.argv[2:]).split(" -- "); R = []; env = dict(os.environ, NP="4", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="4"); os.makedirs("ref", exist_ok=True)
for i, k in enumerate(a[1:]):
    k = k.split(); t = time.time(); print("=====", k, flush=True); subprocess.run(["bash", "-c", "%s -W ignore run3.py %s %s %s tag=r%d" % (sys.executable, sys.argv[1], a[0], " ".join(k[1:]), i)], env=dict(env, GUESS=k[0])); d = json.load(open("out/r%d.json" % i)); d = d["rows"] if isinstance(d, dict) else d; R.append({round(q["t"], 4): q for q in d}); print("took %.0f s; a step %.1f s" % (time.time() - t, np.mean([q["sec"] for q in d])), flush=True)
T = R[-1]
for i, r in enumerate(R[:-1]):
    ts = [t for t in r if t in T]; f = lambda n, s: np.array([s[t]["b0"][n] for t in ts]); m = lambda n: np.abs(f(n, T)).max(); o = [np.abs(f(n, r) - f(n, T)).max() / m(n) for n in ("v", "w")]; c0 = f("c", T)[0]; x = np.abs(f("c", r) - f("c", T)).max() / max(1e-300, np.abs(f("c", T) - c0).max()); s = lambda q: np.array([q[t]["strain_rms"] for t in ts]); E = lambda n, q: np.array([q[t][n] for t in ts])
    print("run", i, a[1 + i], "worst off the last run, share of the largest: speed %.2e spin %.2e way %.2e strain %.2e stored energy %.2e; energy not balanced %.1e of the work" % (*o, x, np.abs(s(r) - s(T)).max() / s(T).max(), np.abs(E("E", r) - E("E", T)).max() / E("E", T).max(), np.abs(E("bal", r)).sum() / np.abs(E("work", r)).max()), flush=True)
