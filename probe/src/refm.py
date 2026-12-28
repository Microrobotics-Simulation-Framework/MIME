"""fitted reference on the paths: python refm.py CASE H STEPS"""
import sys, json, os, time, numpy as np, ref, fresh, many
n, h, S = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 128; os.makedirs('out', exist_ok=True); t = time.time(); r = ref.path(many.get('pa', int(n[2:])) if n[:2] == 'pa' else fresh.trip(n), h=h, dt=1./N, steps=S); json.dump({k: np.array(r[k]).tolist() for k in ('t', 'pose', 'q', 'F')}, open('out/refm_%s_%g_%d_%d.json' % (n, h, S, N), 'w')); print(n, h, 'sec', round(time.time()-t), r['F'][[0, S//2, S-1]].tolist())
