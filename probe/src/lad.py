"""gap ladder in the plane: a body at a gap g from a wall or a fixed disc, steady slow flow, leaves chosen by pick.py.
python lad.py OUT.jsonl CASE GAPEXP [SETS] [POSES] [CHECKS]"""
import sys, json, time, traceback, resource, numpy as np, model as M, space as SP, cases25 as C, pick
SP.WAY = (4, 3, 1); SP.ARM, SP.ZERO = 'B0', 1
RS = dict(M1=(.8, .25, 1, 'P'), M2=(1.6, .5, 2, 'P'), M3=(.8, 1, 4, 'P'), M4=(1.6, 2, 8, 'P'), M5=(3.2, 4, 16, 'P'), M6=(6.4, 8, 32, 'P'),
          k8=(.8, 1, 8, 'P'), k16=(.8, 1, 16, 'P'), k32=(.8, 1, 32, 'P'), r4=(3.2, 1, 4, 'P'), c1=(.8, 1, 4, 'C'), c2=(.8, 2, 4, 'C'), t1=(.8, 1, 4, 'T'))
POSES = [(0.37, 0.21, 0.), (0.11, 0.73, 0.3), (0.5, 0.5, np.pi / 4), (0., 0., 0.)]
W0 = -4.
def circ(c, r, sg=1.): return ('a', c[0], c[1], r, 0., 2 * np.pi, sg)
def walls(): return dict(parts=[('l', -4, -4, -4, 4), ('l', -4, 4, 4, 4), ('l', 4, 4, 4, -4), ('l', 4, -4, -4, -4)])
def case(name, g):
    """the rig's case and my list of shapes (same geometry, written twice)"""
    mot = dict(x={0: ((1, 0), 0)}, y={0: ((0, 1), 0)}, r={0: ((0, 0), 1)}); bx = C.box(-4, 4, -4, 4); sh = [None, walls()]; B = []
    if name == 'dw':
        c = (0., W0 + 1 + g); B = [C.rigid(C.disc(c, 1.))]; sh[0] = dict(parts=[circ(c, 1.)])
    elif name == 'dd':
        c2 = (0.2, -1.3); c = (0.2, -1.3 + 1.6 + g); B = [C.rigid(C.disc(c, 1.)), C.rigid(C.disc(c2, .6))]; sh[0] = dict(parts=[circ(c, 1.)]); sh.append(dict(parts=[circ(c2, .6)]))
    elif name == 'cw':
        a = .8; c = (0., W0 + g + a * np.sqrt(2)); B = [C.rigid(C.rectangle(a, a, c, np.pi / 4))]; V = [(c[0] + a * np.sqrt(2) * np.cos(t), c[1] + a * np.sqrt(2) * np.sin(t)) for t in np.arange(4) * np.pi / 2]
        sh[0] = dict(parts=[('l', *V[i], *V[(i + 1) % 4]) for i in range(4)] + [('v', *v, .2 * a) for v in V])
    elif name == 'pw':
        a, t = 1., .03; c = (0., W0 + g + a + t); B = [C.rigid(C.stadium(a, t, c, np.pi / 2))]
        sh[0] = dict(face=1.6 * t, parts=[('l', c[0] + t, c[1] - a, c[0] + t, c[1] + a), ('l', c[0] - t, c[1] - a, c[0] - t, c[1] + a), ('a', c[0], c[1] + a, t, 0., np.pi, 1.), ('a', c[0], c[1] - a, t, np.pi, 2 * np.pi, 1.)])
    elif name == 'fw':
        a, b = .15, .5; c = (0., W0 + g + b); B = [C.rigid(C.rectangle(a, b, c, 0.))]; V = [(c[0] - a, c[1] - b), (c[0] + a, c[1] - b), (c[0] + a, c[1] + b), (c[0] - a, c[1] + b)]
        sh[0] = dict(parts=[('l', *V[i], *V[(i + 1) % 4]) for i in range(4)] + [('v', *v, .2 * a) for v in V])
    return dict(letter='S', eq='stokes', motions=mot, axes=((1, 0), (0, 1)), report='F, T', box=bx, bodies=B, shapes=sh)
class Scene(M.Scene):
    def cells(s, body=None, box=None, ext=None):
        o = s.opt; f = s.f; r = s.rule = pick.Rule(s.case['shapes'], o['rho'], o['gamma'], o['kappa'], o['beta'], o['mode'], toworld=f.x)
        PAD = 1 if s.case.get('pad') else 0; i0 = np.floor(s.lo / o['h'] - 1e-9).astype(int) - PAD; i1 = np.ceil(s.hi / o['h'] + 1e-9).astype(int) + PAD   # s.lo, s.hi read arcs by their END points only: a round container can stick out
        s.C = r.cells(i0, i1, o['h'], int(o['K_max'])); s.stop = dict(cells=r.capped, levels=0., at=[]); return s.C
M.Scene = Scene
def run(name, g, rs, pose, **kw):
    t = time.time(); rho, gam, kap, mode = RS[rs]; r = dict(case=name, g=g, rs=rs, pose=list(pose), kw=kw)
    try:
        R, z = M.static(case(name, g), tuple(pose), **{**dict(rho=rho, gamma=gam, kappa=kap, beta=1., mode=mode, K_max=19, lu=0), **kw}); s, tr = z['scene'], z['tree']; q = R[0]
        K = np.array([[*p['F'], p['T']] for p in R]).T; lev = tr.lev[tr.leaf]
        r.update(K=K.tolist(), sym=float(abs(K - K.T).max() / abs(K).max()), energy=max(abs(p['dissipation'] / p['power'] - 1) for p in R), area=q['area'], leaves=int(tr.leaf.sum()), bylevel=np.bincount(lev).tolist(), work=int(s.rule.work),
                 mark=list(pick.mark(s.rule, s.C, s.opt['h'])), **{k: q[k] for k in ('levels', 'unknowns', 'rows', 'points', 'iters', 'stop_reached', 'least_pivot', 'capped', 'zeroed', 'tiny')})
        if kw.get('lu'): r['Klu'] = np.array([[*p['F_lu'], p['T_lu']] for p in R]).T.tolist()
    except Exception as e: r.update(error=repr(e)[:200], tb=traceback.format_exc(limit=-3)[-600:])
    r['peak'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); r['wall'] = round(time.time() - t, 1); return r
if __name__ == '__main__':
    out, name, ge = sys.argv[1], sys.argv[2], float(sys.argv[3]); g = 10. ** (-ge)
    sets = sys.argv[4].split(',') if len(sys.argv) > 4 else list(RS); poses = [int(i) for i in sys.argv[5].split(',')] if len(sys.argv) > 5 else [0, 1, 2, 3]; chk = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    jobs = [(rs, i, {}) for rs in sets for i in poses if not (RS[rs][3] in 'CT' and g < 9e-4)]
    if chk: jobs += [(rs, 0, kw) for rs in ('M3', 'M4') if rs in sets for kw in (dict(lu=1), dict(qtol=1e-8, ng=12), dict(stop=1e-13))]
    for rs, i, kw in jobs:
        r = run(name, g, rs, POSES[i], **kw); open(out, 'a').write(json.dumps(r) + '\n')
        print({k: r.get(k) for k in ('case', 'g', 'rs', 'pose', 'kw', 'leaves', 'levels', 'iters', 'stop_reached', 'mark', 'wall', 'peak', 'error', 'tb')}, np.round(np.diag(r['K']), 6).tolist() if 'K' in r else '', flush=True)
