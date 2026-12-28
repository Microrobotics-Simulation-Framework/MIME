"""python run.py OUT CASE : one scene, three codes, three ways of solving; how far does the force move
CASE: rest:GAP | dense:GAP (density/step 1e4) | turn:G0:G1 (density/step 300) | box45:GAP"""
import os, sys, json, time, numpy as np, chk, mscene as ms, sc as S, iface, tru, encl, fem, scene as bsc
from iface import rect, scene
MODES = os.environ.get('MODES', 'mkl,mkl1,splu').split(',')
CODES = os.environ.get('CODES', 'fem,tru,encl').split(',')
th = .41; nr, tx = np.array([-np.sin(th), np.cos(th)]), np.array([np.cos(th), np.sin(th)])
def box(g): return S.fix(iface.turned(scene('t', 't', S.W0(), [S.at(rect(-1, -.5, 1, .5), 3.3, g)]), th, [3.3, 2.]))
def moved(base, p): return iface.scene('t', 't', base['wall'], iface.placed(base, [[*p, 0.]]))
def pct(a, b): return float(100*np.linalg.norm(np.asarray(a)-b)/max(np.linalg.norm(b), 1e-300))
def emit(out, d): d['solves'] = chk.LOG[:]; chk.LOG.clear(); open(out, 'a').write(json.dumps(d)+'\n'); print(json.dumps({k: v for k, v in d.items() if k != 'solves'}), flush=True); [print('  ', l) for l in d['solves']]
def compare(out, case, code, what, fun):
    if code not in CODES: return
    got = {}
    for mode in MODES:
        chk.MODE[0] = mode; t = time.time()
        try: got[mode] = fun(); d = dict(case=case, code=code, what=what, mode=mode, value={k: np.asarray(v).tolist() for k, v in got[mode].items()}, sec=round(time.time()-t, 1))
        except Exception as x: d = dict(case=case, code=code, what=what, mode=mode, stop=repr(x)[-300:])
        if 'mkl' in got and mode in got and mode != 'mkl': d['moved_pct'] = {k: pct(got[mode][k], np.asarray(got['mkl'][k])) for k in got[mode]}
        emit(out, d)
def rest(out, case, g):
    base = box(g)
    for nm, q in (('push', np.r_[-nr, 0.]), ('slide', np.r_[tx, 0.])):
        def f_tru():
            room, B, ref = S.polys(base); s = tru.T(room, B, ref, 0., 1.); return dict(F=(s.F@np.r_[q, 1.])[:2], R=s.R)
        compare(out, case, 'tru', nm, f_tru)
        def f_encl():
            room, B, _ = S.polys(base); sc = ms.scene('s', room, [(B[0], ms.mat(None))], given=[q.tolist()], noload=True, th=0., sh=(0., 0.)); e = encl.Enc(sc, .7).run(); return dict(F=e.F[:2], up=e.Eup[e.m, e.m], lo=e.Elo[e.m, e.m])
        compare(out, case, 'encl', nm, f_encl)
def fem_case(out, case, kind, g):
    C, Sd, mv = bsc.scene(kind, g); P = [np.array(p, float) for p in [C]+list(Sd)]
    def f_fem():
        R, n = fem.solve(P, [p.mean(0) for p in Sd], .5); return dict(R=R, push=np.diag(R))
    compare(out, case, 'fem', kind, f_fem)
def dense(out, case, g, A=1e4):
    base = box(g)
    for nm, q in (('push', np.r_[-nr, 0.]), ('slide', np.r_[tx, 0.])):
        old = moved(base, -q[:2]/A)
        def f_tru():
            r0, B0, ref0 = S.polys(old); w = tru.T(r0, B0, ref0, 0., 1.).flow(q); room, B, ref = S.polys(base); s = tru.T(room, B, ref, A, 1., w); return dict(F=(s.F@np.r_[q, 1.])[:2], R=s.R)
        compare(out, case, 'tru', nm, f_tru)
        def f_encl():
            mk = lambda sc, a: ms.scene('s', S.polys(sc)[0], [(S.polys(sc)[1][0], ms.mat(None))], given=[q.tolist()], noload=True, a=a, th=0., sh=(0., 0.))
            e0 = encl.Enc(mk(old, 0.), 1.5, units=False); e0.above(); w = lambda X: e0.flow(X)[0]; e = encl.Enc(mk(base, A), 2., old=w, nq=12).run(); return dict(F=e.F[:2], up=e.Eup[e.m, e.m], lo=e.Elo[e.m, e.m])
        compare(out, case, 'encl', nm, f_encl)
def turn(out, case, g0, g1, a=300., n=5):
    v = (g0-g1)/n; base = box(g0)
    for after in (1., 0.):
        def f_tru():
            F, w, p = [], None, np.zeros(2)
            for i in range(2*n+1):
                q = np.r_[-nr, 0.] if i <= n else np.r_[tx, 0.]*after
                if i: p = p+v*q[:2]
                room, B, ref = S.polys(moved(base, p)); s = tru.T(room, B, ref, a if i else 0., 1., w); F.append((s.F@np.r_[q, 1.])[:2]); w = s.flow(q)
            return dict(F=F[-1], steps=np.array(F[1:]))
        compare(out, case, 'tru', 'slides' if after else 'stops', f_tru)
if __name__ == '__main__':
    out, case = sys.argv[1], sys.argv[2]; k, *v = case.split(':'); v = [float(x) for x in v]
    if k == 'rest': fem_case(out, case, 'box0', v[0]); rest(out, case, v[0])
    elif k == 'box45': fem_case(out, case, 'box45', v[0]); fem_case(out, case, 'chamber', v[0])
    elif k == 'dense': dense(out, case, v[0])
    else: turn(out, case, *v)
