"""fitted reference on the paths: python refm.py CASE H STEPS"""
import sys, json, os, time, numpy as np, ref, fresh
n, h, S = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); os.makedirs('out', exist_ok=True); t = time.time(); r = ref.path(fresh.march(n), h=h, dt=2./256, steps=S); json.dump({k: np.array(r[k]).tolist() for k in ('t', 'pose', 'q', 'F')}, open('out/refm_%s_%g_%d.json' % (n, h, S), 'w')); print(n, h, 'sec', round(time.time()-t), r['F'][[0, S//2, S-1]].tolist())
