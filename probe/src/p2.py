"""STAB-P2: cell bubbles for the lattice field, and the inf-sup read with the weak mode's anatomy."""
import sys, json, time
from core import *
import cases as C, scipy.linalg as sla

def enrich(S, L, x, w, kinds=('X', 'Y')):
    """candidate A: scalar functions beta_K w_hat (X - Xbar), beta_K w_hat (Y - Ybar) per cell, used by both components (through core's extra-column hook)"""
    nc = L.nx * L.ny
    def parts(x, wh):
        _, _, _, _, cell, loc = L.basis(x); b = 16 * (.25 - loc[:, 0] ** 2) * (.25 - loc[:, 1] ** 2); return cell, loc, b
    cell, loc, b = parts(x, None); _, wh, dwh, *_ = S.fields(x); m0 = np.bincount(cell, w * b * wh, nc); mean = np.stack([np.bincount(cell, w * b * wh * loc[:, k], nc) / np.where(m0 > 0, m0, 1) for k in (0, 1)], 1)
    live = np.flatnonzero(m0 > 0); col = -np.ones(nc, int); col[live] = np.arange(len(live)); nl = len(live)
    def cols(x, wh, dwh):
        cell, loc, b = parts(x, wh); X, Y = loc[:, 0], loc[:, 1]; bx = 16 * (-2 * X) * (.25 - Y ** 2) / L.h; by = 16 * (.25 - X ** 2) * (-2 * Y) / L.h; ok = (col[cell] >= 0) & (wh > 0); q = np.flatnonzero(ok); out = [[], [], []]
        for k in range(len(kinds)):
            z = loc[:, k] - mean[cell, k]; e = np.zeros((len(x), 2)); e[:, k] = 1 / L.h; ph = b * wh; v = [ph * z, (bx * wh + b * dwh[:, 0]) * z + ph * e[:, 0], (by * wh + b * dwh[:, 1]) * z + ph * e[:, 1]]
            for a in range(3): out[a].append(sp.csr_matrix((v[a][q], (q, col[cell[q]])), (len(x), nl)))
        return [sp.hstack(o_, format='csr') for o_ in out]
    S.ridge = cols; L.nn = S.nn0 + len(kinds) * nl; S.n = 2 * L.nn + S.nU; return len(kinds) * nl

def setup(h, off, film, bub, box=12., sides=("left", "right", "bottom"), gap=None, ell=None, nq=5, nc=7, R=6.):
    bx = (-box, box, -box, box) if gap is None else (-box, box, 0., 2 * box); L = Lattice(*bx, h, *C.OFFSETS[off]); bodies = [] if gap is None else [Seg(0, R, (0., R + gap))]
    S = Space(L, bx, list(sides), bodies, ell=h if ell is None else ell, film=film); x, w = quad(L, bx, bodies, nq, nc)
    if bub: enrich(S, L, x, w)
    return L, S, x, w, S.ops(x, w)

def spec(h, off, kind, film, bub, nmode=4, anat=False, **kw):
    L, S, x, w, o = setup(h, off, film, bub, **kw); B, m, _ = o.rows(None, kind); ns = 2 * L.nn; B = B[:, :ns]; G = (o.Pv @ sp.diags(w) @ o.Pv.T).toarray(); K = (o.visc(1.) + o.mass(1.)).tocsr()[:ns][:, :ns]; i = np.flatnonzero(K.diagonal() > 0); K = K[i][:, i]
    D = sp.diags(1 / np.sqrt(K.diagonal())); s = 1 / np.sqrt(m); G = G * s * s[:, None]; Bs = (sp.diags(s) @ B[:, i] @ D).tocsr(); K = D @ K @ D + 1e-14 * sp.eye(len(i)); lu = spl.splu(K.tocsc()); SS = np.zeros((len(m), len(m)))
    for a in range(0, len(m), 500): SS[:, a:a + 500] = Bs @ lu.solve(Bs[a:a + 500].toarray().T)
    SS = (SS + SS.T) / 2; e, V = sla.eigh(G); out = dict(h=h, off=off, rows=kind, film=film, bub=bub, nrow=len(m), n=len(i), dep=int((e < 1e-12).sum()), gram_small=int(((e < 1e-4) & (e > 1e-12)).sum()), **{k: v for k, v in kw.items() if k != 'sides'}, sides=len(kw.get('sides', 'abc')))
    k = e > 1e-12; Z = V[:, k] / np.sqrt(e[k]); b, U = sla.eigh(Z.T @ SS @ Z, subset_by_index=[0, nmode - 1]); c = Z @ U; out['beta'] = np.sqrt(np.abs(b)).round(5).tolist(); out['g'] = [float('%.1e' % z) for z in 1 / (c ** 2).sum(0)]
    if anat: out['anat'] = [anatomy(L, S, o, x, w, o.Pv.T @ (s * c[:, j])) for j in range(nmode)]
    return out

def anatomy(L, S, o, x, w, q):
    """where a pressure function lives and what it is made of, cell by cell: shares of int q^2 in cell-wise 1,X,Y; XY; X^2-1/12, Y^2-1/12; the rest; share near a face; mean n weighted; sign agreement of neighbours' XY coefficient"""
    f = o.mat == -1; nc = L.nx * L.ny; X, Y = o.loc[:, 0], o.loc[:, 1]; tot = (w * q * q)[f].sum(); fam = dict(p1=[np.ones(len(x)), X, Y], xy=[X * Y], sq=[X * X - 1 / 12, Y * Y - 1 / 12]); r = q.copy(); sh = {}; dxy = None
    for nm, fs in fam.items():                     # successive cell-wise least squares on what is left (full cells: the families are orthogonal)
        for fn in fs:
            a = np.bincount(o.cell[f], (w * r * fn)[f], nc) / np.maximum(np.bincount(o.cell[f], (w * fn * fn)[f], nc), 1e-300); p = a[o.cell] * fn; sh[nm] = sh.get(nm, 0) + float((w * (2 * r * p - p * p))[f].sum() / tot); r = r - p
            if nm == 'xy': dxy = a.reshape(L.nx, L.ny)
    sh['rest'] = float((w * r * r)[f].sum() / tot); x0, x1, y0, y1 = S.box; dw = np.minimum.reduce([x[:, 0] - x0, x1 - x[:, 0], x[:, 1] - y0]); 
    for b in S.bodies: dw = np.minimum(dw, b.dist(x)[0])
    sh['near2h'] = float((w * q * q)[f & (dw < 2 * L.h)].sum() / tot); sh['area_near2h'] = float(w[f & (dw < 2 * L.h)].sum() / w[f].sum()); sh['n_mean'] = float((w * q * q * o.nf)[f].sum() / tot); sh['n_max_at_90pct'] = float(np.sort(o.nf[f])[np.searchsorted(np.cumsum((w * q * q)[f][np.argsort(o.nf[f])]) / tot, .9).clip(0, f.sum() - 1)])
    sh['xy_nb_corr'] = float(((dxy[1:] * dxy[:-1]).sum() + (dxy[:, 1:] * dxy[:, :-1]).sum()) / (2 * (dxy ** 2).sum())); sh['centroid'] = [float((w * q * q * x[:, k])[f].sum() / tot) for k in (0, 1)]
    return {k: (round(v, 4) if isinstance(v, float) else [round(z, 2) for z in v]) for k, v in sh.items()}

if __name__ == '__main__':
    out = sys.argv[1]
    for a in sys.argv[2:]:
        kw = json.loads(a); t = time.time(); r = spec(**kw); r['sec'] = round(time.time() - t); open(out, 'a').write(json.dumps(r) + "\n"); print(json.dumps(r), flush=True)
