"""int3 (lead89): the tetrahedral M's suite (r2t's engine.mtet, an arm on M.kind; flow/SPIKE_W84_R2T.md, SPIKE_W84_DG1X.md).
usage: python -I -B suite/tet.py dg1 <out.jsonl> <case> [rung=micro]       case: centred | vtx | edge | face | cell
       python -I -B suite/tet.py k1b <out.jsonl> [rung=micro] [poses=centred,off]
'TEST <name> <pose> PASS|FAIL|MEASURED value=..' (value = measured / its line), 'TEST <name>@plant_.. DETECTED|MISSED'; exit 0 only if
no test fails and no plant is missed.
- dg1 (r2t's DG1, DG1X's floor): a rim vertex placed bitwise on an M vertex, hex-edge mid, face centre or cell centre (or the
  centred pose, M's lattice planes in the rim's side planes), at the exact pose and at +-1e-13, +-1e-9 along a generic direction.
  K0's surface route on M's cut cells (mtet.surface_check, the tie decided once per (side plane, face), mtet.CONE_TIE 'face') is
  judged per cut cell against DG1X's rounding floor floor1 = eps X L / Ab (X the cell's largest coordinate, L the total edge length
  of every polygon the route sums, Ab the cell's outside surface area): K0_surface_floor PASS iff max c1 / floor1 <= 1 at the point.
  c2 / floor2 (floor2 = floor1 D / cbrt V_out, D the outside part's extent) is MEASURED. The control, every exact pose: the tie
  removed ('none', a face in a side plane kept by both cones) must break the floor (@plant_no_tiebreak DETECTED). r2t's as-built
  tie ('normal') is MEASURED beside it at every point (DG1X: 11 to 43 x floor1 at every -1e-13 point). Layout: the as-built rim
  (bilinear, q2), named, as r2t and DG1X measured it (lead85's default build).
- k1b (r2t's K1b, T1's control): the constraint's closure on M's pressure rows, the adjoint form (Ba) against the divergence form
  (Bd), row-relative on live rows and free columns; judged at 1e-12 (r2t's line) on the default build (the lead layout) with M on
  conforming P2 tetrahedra (the geometric split); the plant, one hex flipped to the other diagonal (flip 1,1,1,0, r2t's), must read
  above the line (r2t: 0.50 to 0.52). Closure (K0, K1) cannot see that non-conformity; K1b can. On hexes K1b reads 1e-8 to 2e-7
  (r2t, cause unconfirmed), so it is a tet test only."""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
import numpy as np   # noqa: E402
from engine import rt, mtet   # noqa: E402
from engine import geo as g   # noqa: E402
from engine.rt import put, EXACT, BCO   # noqa: E402
from engine.core import Geo, setup, calibrate, assemble, m_surface_check   # noqa: E402
from engine.dg import build_dg   # noqa: E402
from engine.declared import set_override   # noqa: E402

RES = []
EPS = np.finfo(float).eps
RUNGS = {'micro': dict(hM=1.0, ny=6, n=2, h80=dict(XT=4.0, ngl=1, Kf=4, declares=['Kf'])), 'duct': dict(hM=1.0, n=2, ny=8)}   # r2t's dg1.py
DIR = np.array([1.0, 0.7, 0.4]) / np.linalg.norm([1.0, 0.7, 0.4])
DELTAS = (0.0, 1e-13, -1e-13, 1e-9, -1e-9)
ASBUILT = dict(layout='bilinear', rim='q2')
ASBUILT_OV = {'rim_rule': "the as-built rim (bilinear, q2), as r2t's DG1 and DG1X measured it (lead85's default), comparison arm"}
K1B_LINE = 1e-12
FLIP = (1, 1, 1, 0)


def say(name, pose, value, kind='test', **rec):
    v = ('DETECTED' if value else 'MISSED') if kind == 'plant' else ('MEASURED' if kind == 'measured' else ('PASS' if value <= 1 else 'FAIL'))
    RES.append((name, pose, v)); put(stage='test', name=name, pose=pose, value=float(value), verdict=v, **rec, ok=True)
    print(f'TEST {name} {pose} {v} value={float(value):.3e}', flush=True)


# ---------------------------------------------------------------- DG1 (r2t's target and place, dg1.py; DG1X's geometry, x2.py)
def target(M, case):
    nx, ny, nz = M.dims; i = np.arange(M.nn); a, b, c = i // (ny * nz), (i // nz) % ny, i % nz
    kind = (a % 2) + (b % 2) + (c % 2); want = dict(vtx=0, edge=1, face=2, cell=3)[case]
    X = M.X; ok = (kind == want) & (X[:, 0] > 1.6) & (X[:, 0] < 3.2) & (X[:, 1] > 0.3) & (X[:, 1] < 1.3) & (np.abs(X[:, 2]) < 0.7)
    if want == 1:
        ok &= (a % 2 == 1)
    return X[np.nonzero(ok)[0][0]]


def place(off, tgt):
    c = tgt - off
    for _ in range(64):
        r = c + off
        if np.array_equal(r, tgt):
            return c, True
        c = np.where(r > tgt, np.nextafter(c, -np.inf), np.where(r < tgt, np.nextafter(c, np.inf), c))
    return c, False


def edges(P):
    return float(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1).sum()) if len(P) else 0.0


def geometry(G, e):
    """DG1X's x2.geometry: total edge length and extent of the polygons the surface route sums for cell e (the face parts by the
    check's own cone_part, and the rim pieces)"""
    M = G.M; L = 0.0; pts = []
    for f in range(4):
        R = M.Xc[e][mtet.FACES[f]]
        for t in G.tri_cand(e):
            P = g.clip_poly(mtet.cone_part(R, G.planes[t]), *G.planes[t][3])
            if len(P):
                L += edges(P); pts.append(P)
    for t in sorted({int(t) for (t, e_, X, w) in G.pieces if int(e_) == e}):
        P = G.tri[t].copy()
        for f in range(4):
            P = mtet.clip_face(P, M, e, f)
            if not len(P):
                break
        if len(P):
            L += edges(P); pts.append(P)
    Pa = np.vstack(pts) if pts else np.zeros((1, 3))
    return L, float(np.linalg.norm(Pa.max(0) - Pa.min(0)))


def surface(G, tie):
    keep = mtet.CONE_TIE[0]; mtet.CONE_TIE[0] = tie
    try:
        return m_surface_check(G, route='pos_own')
    finally:
        mtet.CONE_TIE[0] = keep


def run_dg1(case, rung):
    a, T, B_, sp3, M0 = setup(dict(xbs=[0.0], cy=0.0, cz=0.0)); b, mco, bco = calibrate(sp3); BCO[0] = bco; EXACT[0] = True
    M = mtet.TetDuct(M0, 'geometric'); set_override(ASBUILT_OV)
    G0 = Geo(a, B_, M0, (0.0, 0.0, 0.0), mcells=np.zeros(0, int), override=ASBUILT_OV, **ASBUILT); off = G0.tri.reshape(-1, 3) - G0.c
    vtx = off[np.argmax(off[:, 0])]
    if case == 'centred':
        c0, exact = np.zeros(3), True; tgt = vtx
    else:
        tgt = target(M0, case); c0, exact = place(vtx, tgt)
    put(stage='case', case=case, target=[float(x) for x in tgt], c=[float(x) for x in c0], exact=bool(exact), ok=bool(exact))
    if not exact:
        say('DG1_placed_bitwise', case, 2.0, n_tries=64); return
    for dl in DELTAS:
        tp = time.time(); pose = '%s/%g' % (case, dl); G = Geo(a, B_, M, tuple(float(x) for x in (c0 + dl * DIR)), override=ASBUILT_OV, **ASBUILT)
        if dl == 0.0 and case != 'centred':
            hit = bool((np.abs(G.tri.reshape(-1, 3) - tgt).max(1) == 0).any())
            put(stage='placed', pose=pose, vertex_on_rim_bitwise=hit, ok=hit)
        arms = {'face': surface(G, 'face'), 'normal': surface(G, 'normal')}
        if dl == 0.0:
            arms['none'] = surface(G, 'none')
        fl = {}
        for e in arms['face']:
            L, D = geometry(G, e); X = float(np.abs(M.Xc[e]).max()); V, Ab = arms['face'][e][2], arms['face'][e][3]
            fl[e] = (EPS * X * L / Ab, EPS * X * L * D / (Ab * np.cbrt(V)), L, D, X)
        r = {k: (max(v[e][0] / fl[e][0] for e in v), max(v[e][1] / fl[e][1] for e in v), max(v[e][0] for e in v)) for k, v in arms.items()}
        worst = max(arms['face'], key=lambda e: arms['face'][e][0] / fl[e][0])
        say('K0_surface_floor', pose, r['face'][0], c1_max=r['face'][2], worst_cell=int(worst), worst=dict(c1=arms['face'][worst][0],
            floor1=fl[worst][0], V=arms['face'][worst][2], Ab=arms['face'][worst][3], L=fl[worst][2], X=fl[worst][4]), ncut=len(arms['face']),
            npieces=len(G.pieces), tie='face')
        say('K0_surface_floor2', pose, r['face'][1], kind='measured', tie='face')
        say('K0_surface_floor_normal_tie', pose, r['normal'][0], kind='measured', c1_max=r['normal'][2], c2_ratio=r['normal'][1],
            note="r2t's as-built tie (core._cone_part: the band on the running polygon, decided by the normal's sign)")
        if dl == 0.0:
            say('K0_surface_floor@plant_no_tiebreak', pose, r['none'][0] > 1, kind='plant', ratio=r['none'][0], c1_max=r['none'][2])
        put(stage='point_done', pose=pose, t=round(time.time() - tp, 1), ok=True)


# ---------------------------------------------------------------- K1b (r2t's t1.t_adj)
def k1b(G, A, Q):
    o1 = Q['o1']; fr = ~A['dir']; Ba = Q['Ba'][:o1].tocsr(); Bd = Q['Bd'][:o1].tocsr()
    if Ba.shape != Bd.shape:
        return None, dict(skipped='shapes differ')
    Ba, Bd = Ba[:, fr], Bd[:, fr]; D = abs(Ba - Bd).max(axis=1).toarray().ravel()
    s_ = np.maximum(abs(Ba).max(axis=1).toarray().ravel(), abs(Bd).max(axis=1).toarray().ravel()); lv = s_ > 0; r = D[lv] / s_[lv]
    worst = int(np.nonzero(lv)[0][np.argmax(r)])
    return float(r.max()), dict(n_rows=int(lv.sum()), worst_row=worst, n_rows_above_line=int((r > K1B_LINE).sum()))


def run_k1b(rung, poses):
    from suite import POSES
    for pose in poses:
        for flip in (None, FLIP):
            tp = time.time(); set_override(None)
            a, T, B_, sp3, M0 = setup(POSES[pose]); b, mco, bco = calibrate(sp3); BCO[0] = bco; EXACT[0] = True
            M = mtet.TetDuct(M0, 'geometric', flip); chk = None
            if flip is None:
                chk = mtet.check_build(M)
            G = Geo(a, B_, M, (a['xbs'][0], a['cy'], a['cz'])); A = assemble(G, 'HY', b, mco); Q = build_dg(G, A, bco, mco)
            v, rec = k1b(G, A, Q)
            if flip is None:
                say('K1b_adj_div_M', pose, (v if v is not None else np.inf) / K1B_LINE, k1b=v, line=K1B_LINE, build_check=chk,
                    layout=G.layout, rim=G.rim, **rec)
            else:
                say('K1b_adj_div_M@plant_flipped_hex', pose, v is not None and v > K1B_LINE, kind='plant', k1b=v, flip=list(FLIP), **rec)
            put(stage='pose_done', pose=pose, flip=flip, t=round(time.time() - tp, 1), ok=True)


def code_sha():
    root = os.path.dirname(HERE); fs = ['engine/' + f for f in sorted(os.listdir(os.path.join(root, 'engine'))) if f.endswith('.py')]
    return {f: hashlib.sha256(open(os.path.join(root, f), 'rb').read()).hexdigest() for f in fs + ['suite/tet.py']}


def main():
    mode, out = sys.argv[1], sys.argv[2]; opt = dict(rung='micro', poses='centred,off')
    pos = [x for x in sys.argv[3:] if '=' not in x]
    for x in sys.argv[3:]:
        if '=' in x:
            k, v = x.split('=', 1); opt[k] = v
    rung = RUNGS[opt['rung']]
    rt.start(dict(rung, tag='tet-%s-%s' % (mode, opt['rung'])), out, echo=False); t0 = time.time()
    put(stage='code', sha256=code_sha(), argv=sys.argv[1:], cone_tie=mtet.CONE_TIE[0], cone_band=mtet.CONE_BAND, ok=True)
    if mode == 'dg1':
        run_dg1(pos[0], rung)
    elif mode == 'k1b':
        run_k1b(rung, opt['poses'].split(','))
    else:
        raise SystemExit('mode: dg1 | k1b')
    tests = [r for r in RES if '@' not in r[0]]; plants = [r for r in RES if '@' in r[0]]
    nfail = sum(v == 'FAIL' for _, _, v in tests); nmiss = sum(v == 'MISSED' for _, _, v in plants)
    put(stage='summary', n_tests=len(tests), n_fail=nfail, n_measured=sum(v == 'MEASURED' for _, _, v in tests), n_plant_draws=len(plants),
        n_missed=nmiss, t_total=round(time.time() - t0, 1), ok=True)
    print(f'SUITE tet {mode} {opt["rung"]}: tests {len(tests)} fail {nfail}; plants {len(plants)} missed {nmiss}; {time.time() - t0:.0f} s', flush=True)
    sys.exit(1 if (nfail or nmiss) else 0)


if __name__ == '__main__':
    main()
