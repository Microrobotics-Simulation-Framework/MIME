"""join3.py out.jsonl ecc h L m pose.. key=val..: the selection of core.py on a 3-D case (two spheres, nested levels), leaf pieces from disc.py.
keys: tau, Hb (block edge in lattice cells), rs, chain, ex (1: dense spectrum on the shared unknowns), modes"""
import sys, os, json, time, numpy as np, scipy.sparse as sp
from geom import Rig, pose
from disc import Disc
import core
from core import edges, nsteps, pick, precond, spectrum, cg, cheb, chain, reference

def system(ecc, h, L, m, p, Hb):
    if str(p).lstrip('-').isdigit(): rig = Rig(*pose(int(p)), ecc, h, L, m)
    else: c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'xcases.json')))[p]; rig = Rig(c['off'], c['d'], ecc, h, L, m)   # a named pose of the list of hard cases, at this lattice step
    dc = Disc(rig); dc.assemble(); n = dc.n; lv = dc.leaves; dg = np.zeros(n)
    for c, D in zip(dc.cols, dc.D): np.add.at(dg, c, (D ** 2).sum(0))
    assert dg.min() > 0; sc = 1 / np.sqrt(dg); rn = np.array([np.linalg.norm(b * sc[c], axis=1) for b, c in zip(dc.B, dc.cols)]); assert rn.min() > 0
    leaf = []; R, C, V, R2, C2, V2 = [], [], [], [], [], []
    for i, (c, D, B) in enumerate(zip(dc.cols, dc.D, dc.B)):
        c = np.asarray(c); Ds = D * sc[c]; Ke = Ds.T @ Ds; Bc = B * sc[c] / rn[i][:, None]; leaf.append((c, Ke, Bc))
        R.append(np.repeat(c, len(c))); C.append(np.tile(c, len(c))); V.append(Ke.ravel()); R2.append(np.repeat(np.arange(4 * i, 4 * i + 4), len(c))); C2.append(np.tile(c, 4)); V2.append(Bc.ravel())
    cat = np.concatenate; Kg = sp.csr_matrix((cat(V), (cat(R), cat(C))), (n, n)); Bn = sp.csr_matrix((cat(V2), (cat(R2), cat(C2))), (4 * len(lv), n))
    e = np.array(edges(0, rig.n0, Hb)); key = []
    for l in lv:
        J = np.floor((l.x0 + l.h / 2 - rig.org) / rig.h).astype(int); key.append(tuple(int(v) for v in np.searchsorted(e, J, 'right') - 1))
    info = dict(n=n, leaves=len(lv), by_level=[sum(l.k == k for l in lv) for k in range(L + 1)], smallest=float(min(l.vol / l.h ** 3 for l in lv)), rown=(float(rn.min()), float(rn.max())), block_edges=e.tolist())
    return core.Pieces(n, leaf, key, Kg, Bn), info

def go(out, ecc, h, L, m, p, tau=2., Hb=3, rs='0,1e2,1e4,1e6', chain_=0, ex=1, modes='tau,none,plant', tol=1e-8, forms='S'):
    t0 = time.time(); s, o = system(ecc, h, int(L), m, p, int(Hb)); n = s.n; mG = len(s.G); kc, touch = s.colours()
    o.update(ecc=ecc, h=h, L=int(L), m=m, pose=str(p), tau=tau, Hb=int(Hb), rows=int(s.Bn.shape[0]), nG=mG, nblock=len(s.blocks), kc=kc, touch=touch, psz=[len(b['S']) for b in s.blocks], multmax=int(s.mult.max()), runs=[])
    print('3-D', {k: o[k] for k in ('n', 'leaves', 'by_level', 'smallest', 'nG', 'nblock', 'kc', 'touch')}, flush=True); ref = None
    if chain_:
        # mu from the dense rows; the test load has a known answer in the rows' kernel (a random load would be carried by K's weakest directions)
        ref, rd = reference(s); Bd = s.Bn.toarray(); g = np.random.default_rng(11); x = g.standard_normal(n); x -= Bd.T @ (np.linalg.pinv(Bd @ Bd.T, hermitian=True, rcond=1e-12) @ (Bd @ x)); f = s.K @ x + s.Bn.T @ g.standard_normal(Bd.shape[0])
        ref = (f, x, rd['mu'], float(np.sqrt(x @ (s.K @ x)))); rd['known_rows'] = float(np.linalg.norm(Bd @ x)); del Bd
        try: import scipy.sparse.linalg as sla; rd['K_least'] = float(sla.eigsh(s.K.tocsc(), k=1, sigma=0, which='LM', return_eigenvectors=False)[0])
        except Exception as E: rd['K_least'] = repr(E)[:60]
        o.update(rd); print('mu', rd['mu'], 'null rows', rd['nullB'], 'K least', rd['K_least'], flush=True)
    for r in [float(x) for x in str(rs).split(',')]:
        rec = dict(r=r)
        try: s.build(r)
        except Exception as E: rec['error'] = repr(E)[:160]; o['runs'].append(rec); print('build failed at r', r, rec['error'], flush=True); continue
        for form in forms.split(','):
            P = s.patches(form); A = s.Sg; m_ = n if form == 'V' else mG; lo_p = 1 / max(1., tau); kcf = kc if form == 'S' else None
            fr = dict(kc=kcf, lo_proved=lo_p, N_proved=nsteps(lo_p, kc, tol) if form == 'S' else None, eigfail=sum(pp['fail'] is not None for pp in P), fac=int(sum(len(pp['idx']) ** 2 for pp in P)), intfac=int(sum(len(b['I']) ** 2 for b in s.blocks)))
            for md in modes.split(','):
                C, info = pick(P, m_, tau, 'none' if md == 'none' else 'tau', 0.9 if md == 'plant' else 1.); g = dict(D=int(C.shape[1]), frac_n=C.shape[1] / n, frac_m=C.shape[1] / m_, per=[i['kept'] for i in info], inf=int(sum(i['inf'] for i in info)), big=int(sum(i['big'] for i in info)), recheck_max=max([i['recheck'] for i in info if i['recheck'] is not None], default=None), flagged=sum(1 for i in info if i['recheck'] is not None and i['recheck'] > tau * (1 + 1e-9)), colnnz=int((C != 0).sum()))
                if md == 'plant': g['changed'] = sum(1 for a, b in zip(g['per'], fr['tau']['per']) if a != b)
                if ex and form == 'S':
                    try:
                        M, rk, bad = precond(A, P, C); w, how = spectrum(A, M); g.update(rank=rk, bad=bad, how=how, lo=float(w[0]), hi=float(w[-1]), cg=cg(A, M))
                        if md == 'tau':
                            rng = np.random.default_rng(3); xs = rng.standard_normal(m_); b = A @ xs; x = cheb(A, M, b, lo_p, kc, fr['N_proved']); e = x - xs; g['cheb'] = float(np.sqrt(e @ (A @ e) / (xs @ b)))
                            if chain_ and r > 0: g['chain'] = chain(s, r, M, lo_p, kc, ref, tol)
                    except Exception as E: g['error'] = repr(E)[:160]
                fr[md] = g; print(f"3-D ecc {ecc} L {L} pose {p} r {r:g} {form} {md}: D {g['D']} ({100 * g['frac_n']:.1f} % of n) inf {g['inf']} big {g['big']} recheck {g['recheck_max']} flagged {g['flagged']} | lo {g.get('lo')} hi {g.get('hi')} cg {g.get('cg')} cheb {g.get('cheb')} proved [{lo_p}, {kc}] N {fr['N_proved']} {g.get('error', '')}", flush=True)
                if 'chain' in g: ch = g['chain']; print('   chain: nout', ch['nout'], 'total', ch['total'], 'err', ch['err_at_nout'], 'exact inner', ch['exact']['err'][:5], flush=True)
            rec[form] = fr
        o['runs'].append(rec)
    o['sec'] = round(time.time() - t0); open(out, 'a').write(json.dumps(o, default=lambda v: v.item() if hasattr(v, 'item') else str(v)) + '\n')

if __name__ == '__main__':
    kw = {}; ps = []
    for a in sys.argv[6:]:
        if '=' in a: k, v = a.split('='); k = 'chain_' if k == 'chain' else k; kw[k] = v if k in ('modes', 'rs', 'forms') else float(v)
        else: ps.append(a)
    for a in ps:
        try: go(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), a, **kw)
        except Exception as E: import traceback; traceback.print_exc(); open(sys.argv[1], 'a').write(json.dumps(dict(args=sys.argv[2:6], pose=a, error=repr(E))) + '\n')
