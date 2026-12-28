"""mesh recipes for dense scenes, on an eighth of a centred scene. python octant.py kind lev p first slope band out"""
import sys; import softfe as f; from softfe import *
k, lev, p, a, b, w, out = sys.argv[1:]; f.MESH.update(first=float(a), slope=float(b), band=float(w))
S = sc.press(100, .1, 10000, (4, 3, 3)) if k == 'press' else sc.sheet(100, .1, 0., None, 10000, (4, 3, 3)); S['loads'] = {n: S['loads'][n] for n in ('squeeze', 'slide', 'push_x', 'push_z', 'shear_xz', 'stretch_z', 'bend') if n in S['loads']}; S['opens'] = []
M = Tensor(S, float(lev), int(p), 'xyz'); print('CELLS', M.n, 3 * len(M.X), sys.argv[1:]); 
if out == 'count': sys.exit()
R = f.run(M); np.savez(out, **R); print(*('%s %.5g %.5g %.5g |' % (n, R['C'][i, i], R['D_water'][i, i], R['D_bodies'][0, i, i]) for i, n in enumerate(R['names'])))
