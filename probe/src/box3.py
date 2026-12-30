"""Box in a closed box room, full flow equations (viscosity 1, fluid density rho), solved on a graded grid that is fixed to the box (its planes lie on the box's faces); the room's walls pass through the grid.
Speeds are those seen from the room, written along the box's axes. Second order in time; pressure and speed iterated 'it' times a step. Force from the weak form (links to the body, pressure, half cells).
python box3.py OUT.npz key=value ...
scene=straight|slant|turn|free (scenes3.py); rho; carry=1|0; start=soft|sudden; d (smallest cell), g (growth), hm (largest cell), dt, T, it, out"""
import sys, time, json, numpy as np, numba as nb
from scipy.linalg import eigh, expm
from scenes3 import scene3
a = dict(scene='straight', halt='0', rho='10', carry='1', start='soft', d='.06', g='1.25', hm='.4', dt='.02', T='1.6', it='20', stop='1e-4', out='.05', first='1e-3', save='0', tol='1e-6', fit='2', order='2', full='', init='', grid='', solve='', cure='', deep='.5')
for q in sys.argv[2:]: k, v = q.split('='); assert k in a, k; a[k] = v
fl = lambda k: float(a[k]); rho, carry, dtm, T, tol = [fl(k) for k in 'rho carry dt T tol'.split()]; S = scene3(a['scene'], a['start'], rho, fl('halt')); H = np.array(S['half']); L = np.array(S['room']); free = S['free']; IT = int(a['it'])
t00 = time.time()
def axis1(h, lo, hi):
    """faces along one axis: planes at -h, h, cells growing away from them, past lo and hi"""
    d, g, hm = fl('d'), fl('g'), fl('hm')
    def grow(len_):
        c = []; s = d
        while sum(c) < len_: c.append(s); s = min(s*g, hm)
        return np.cumsum(c)
    m = grow(h); n = len(m); e = np.r_[0, m]*h/m[-1]                                      # half of the inside, first cell about d
    ins = np.r_[-h+e, (h-e)[::-1][1:]]; up = h+grow(hi-h+1.2*hm); dn = -h-grow(-lo-h+1.2*hm); fc = np.r_[dn[::-1], ins, up]; fc[len(dn)-1] = -h-(ins[1]-ins[0]) ; up0 = len(dn)+len(ins); fc[up0] = h+(ins[1]-ins[0]); return fc
pose0 = [S['pose'](t) for t in np.linspace(0, T, 41)] if not free else S['reach']
cor = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])*L; pr = np.concatenate([(cor-c)@Q for c, Q in pose0]); rm = np.sqrt((pr**2).sum(1)).max(); X = [axis1(H[i], -rm if free else pr[:, i].min(), rm if free else pr[:, i].max()) for i in range(3)]
C = [(x[1:]+x[:-1])/2 for x in X]; h = [np.diff(x) for x in X]; n = [len(c) for c in C]; box1 = [abs(C[i]) < H[i] for i in range(3)]; nn = tuple(n)
bx = box1[0][:, None, None] & box1[1][None, :, None] & box1[2][None, None]; vol = h[0][:, None, None]*h[1][None, :, None]*h[2][None, None]
SH = [tuple(n[j]+(i == j) for j in range(3)) for i in range(3)]; P = [[X[j] if i == j else C[j] for j in range(3)] for i in range(3)]; D = [[np.r_[h[j][0], np.diff(C[j]), h[j][-1]] if i == j else h[j] for j in range(3)] for i in range(3)]
ax = lambda v, j: v.reshape([-1 if q == j else 1 for q in range(3)])
par = dict(parallel=True, fastmath=True, cache=False)
@nb.njit(**par)
def amul(u, y, ty, xd, cm, Dx, Dy, Dz, lx, ly, lz, o):
    """y = (cm vol u - lap u) on unknown nodes, u taken as nought elsewhere; walls of the body across the grid line at half distance; o = own axis"""
    for i in nb.prange(1, u.shape[0]-1):
        for j in range(1, u.shape[1]-1):
            for k in range(1, u.shape[2]-1):
                if ty[i, j, k] != 0: y[i, j, k] = 0; continue
                ax_, ay, az = Dy[j]*Dz[k], Dx[i]*Dz[k], Dx[i]*Dy[j]; s = 0.; dg = cm*ax_*Dx[i]+xd[i, j, k]; c = u[i, j, k]
                for (ii, jj, kk, w, q) in ((i-1, j, k, ax_/lx[i-1], 0), (i+1, j, k, ax_/lx[i], 0), (i, j-1, k, ay/ly[j-1], 1), (i, j+1, k, ay/ly[j], 1), (i, j, k-1, az/lz[k-1], 2), (i, j, k+1, az/lz[k], 2)):
                    t = ty[ii, jj, kk]
                    if t == 0: s += w*(c-u[ii, jj, kk])
                    elif t == 2 and q != o: s += 2*w*c
                    else: s += w*c
                y[i, j, k] = dg*c+s
@nb.njit(**par)
def bnd(R, u, b, dg, ty, xd, cm, Dx, Dy, Dz, lx, ly, lz, o):
    """adds the known neighbours to the load; dg = diagonal"""
    for i in nb.prange(1, u.shape[0]-1):
        for j in range(1, u.shape[1]-1):
            for k in range(1, u.shape[2]-1):
                dg[i, j, k] = 1.
                if ty[i, j, k] != 0: b[i, j, k] = 0; continue
                ax_, ay, az = Dy[j]*Dz[k], Dx[i]*Dz[k], Dx[i]*Dy[j]; e = cm*ax_*Dx[i]+xd[i, j, k]
                for (ii, jj, kk, w, q) in ((i-1, j, k, ax_/lx[i-1], 0), (i+1, j, k, ax_/lx[i], 0), (i, j-1, k, ay/ly[j-1], 1), (i, j+1, k, ay/ly[j], 1), (i, j, k-1, az/lz[k-1], 2), (i, j, k+1, az/lz[k], 2)):
                    t = ty[ii, jj, kk]
                    if t == 2 and q != o: e += 2*w; b[i, j, k] += w*(R[ii, jj, kk]+R[i, j, k])
                    else:
                        e += w
                        if t != 0: b[i, j, k] += w*u[ii, jj, kk]
                dg[i, j, k] = e
@nb.njit(**par)
def pull(R, u, ty, Dx, Dy, Dz, lx, ly, lz, px, py, pz, o):
    """rubbing of the body on the fluid through its links: force component o, and its lever sums with the wall point"""
    r0 = 0.; r1 = 0.; r2 = 0.; r3 = 0.
    for i in nb.prange(1, u.shape[0]-1):
        for j in range(1, u.shape[1]-1):
            for k in range(1, u.shape[2]-1):
                if ty[i, j, k] != 0: continue
                ax_, ay, az = Dy[j]*Dz[k], Dx[i]*Dz[k], Dx[i]*Dy[j]
                for (ii, jj, kk, w, q) in ((i-1, j, k, ax_/lx[i-1], 0), (i+1, j, k, ax_/lx[i], 0), (i, j-1, k, ay/ly[j-1], 1), (i, j+1, k, ay/ly[j], 1), (i, j, k-1, az/lz[k-1], 2), (i, j, k+1, az/lz[k], 2)):
                    if ty[ii, jj, kk] != 2: continue
                    if q == o: f = w*(R[ii, jj, kk]-u[i, j, k]); x, y, z = px[ii], py[jj], pz[kk]
                    else: f = w*(R[ii, jj, kk]+R[i, j, k]-2*u[i, j, k]); x, y, z = (px[ii]+px[i])/2, (py[jj]+py[j])/2, (pz[kk]+pz[k])/2
                    r0 += f; r1 += f*x; r2 += f*y; r3 += f*z
    return r0, r1, r2, r3
@nb.njit(**par)
def conv(u, ur, vr, wr, v, w, O1, O2, N, hx, hy, hz, Dx):
    """axes in the order own, next, next but one: change of u by carrying (flux form, plain means: keeps energy) and by the frame's turning"""
    for i in nb.prange(1, u.shape[0]-1):
        for j in range(1, u.shape[1]-1):
            for k in range(1, u.shape[2]-1):
                c = u[i, j, k]; A = hy[j]*hz[k]; f = A*((ur[i, j, k]+ur[i+1, j, k])*(c+u[i+1, j, k])-(ur[i, j, k]+ur[i-1, j, k])*(c+u[i-1, j, k]))/4
                h0, h1 = hx[i-1]/2, hx[i]/2
                f += hz[k]*((h0*vr[i-1, j+1, k]+h1*vr[i, j+1, k])*(c+u[i, j+1, k])-(h0*vr[i-1, j, k]+h1*vr[i, j, k])*(c+u[i, j-1, k]))/2
                f += hy[j]*((h0*wr[i-1, j, k+1]+h1*wr[i, j, k+1])*(c+u[i, j, k+1])-(h0*wr[i-1, j, k]+h1*wr[i, j, k])*(c+u[i, j, k-1]))/2
                N[i, j, k] = f/(A*Dx[i])
                if O1 != 0 or O2 != 0: N[i, j, k] += O1*(w[i-1, j, k]+w[i, j, k]+w[i-1, j, k+1]+w[i, j, k+1])/4-O2*(v[i-1, j, k]+v[i, j, k]+v[i-1, j+1, k]+v[i, j+1, k])/4
@nb.njit(**par)
def dot(x, y):
    s = 0.
    for i in nb.prange(x.shape[0]):
        q = 0.
        for j in range(x.shape[1]):
            for k in range(x.shape[2]): q += x[i, j, k]*y[i, j, k]
        s += q
    return s
@nb.njit(**par)
def axpy(x, y, c, e):
    """y = e y + c x"""
    for i in nb.prange(x.shape[0]):
        for j in range(x.shape[1]):
            for k in range(x.shape[2]): y[i, j, k] = e*y[i, j, k]+c*x[i, j, k]
@nb.njit(**par)
def lapp(p, y, fc, hx, hy, hz, dx, dy, dz):
    for i in nb.prange(1, p.shape[0]-1):
        for j in range(1, p.shape[1]-1):
            for k in range(1, p.shape[2]-1):
                if not fc[i, j, k]: y[i, j, k] = 0; continue
                c = p[i, j, k]; s = 0.; A = hy[j]*hz[k]; B = hx[i]*hz[k]; E = hx[i]*hy[j]
                if fc[i-1, j, k]: s += A/dx[i-1]*(c-p[i-1, j, k])
                if fc[i+1, j, k]: s += A/dx[i]*(c-p[i+1, j, k])
                if fc[i, j-1, k]: s += B/dy[j-1]*(c-p[i, j-1, k])
                if fc[i, j+1, k]: s += B/dy[j]*(c-p[i, j+1, k])
                if fc[i, j, k-1]: s += E/dz[k-1]*(c-p[i, j, k-1])
                if fc[i, j, k+1]: s += E/dz[k]*(c-p[i, j, k+1])
                y[i, j, k] = s
dC = [np.diff(c) for c in C]; ev = []
for j in range(3):
    K = np.zeros((n[j], n[j])); q = np.arange(n[j]-1); K[q, q] += 1/dC[j]; K[q+1, q+1] += 1/dC[j]; K[q, q+1] -= 1/dC[j]; K[q+1, q] -= 1/dC[j]; ev.append(eigh(K, np.diag(h[j])))
lam = ev[0][0][:, None, None]+ev[1][0][None, :, None]+ev[2][0][None, None]; lam[0, 0, 0] = 1; il = 1/lam; il[0, 0, 0] = 0
def fast(r):
    r = np.tensordot(ev[0][1].T, r, 1); r = np.matmul(ev[1][1].T, r); r = np.matmul(r, ev[2][1])*il; r = np.matmul(r, ev[2][1].T); r = np.matmul(ev[1][1], r); return np.tensordot(ev[0][1], r, 1)
def pcg(b, x, A, M, tol, ref=None, mx=300):
    y = np.zeros_like(b); A(x, y); r = b-y; z = M(r); p = z.copy(); rz = dot(r, z); r0 = ref or dot(b, M(b)); k = 0
    while rz > tol**2*max(r0, 1e-300) and k < mx: A(p, y); al = rz/dot(p, y); axpy(p, x, al, 1.); axpy(y, r, -al, 1.); z = M(r); q = dot(r, z); axpy(z, p, 1., q/rz); rz = q; k += 1
    return x, k
sl = lambda j, s: tuple(s if q == j else slice(None) for q in range(3))
def rigid(V, w): return [V[i]+w[(i+1) % 3]*ax(P[i][(i+2) % 3], (i+2) % 3)-w[(i+2) % 3]*ax(P[i][(i+1) % 3], (i+1) % 3)+np.zeros(SH[i]) for i in range(3)]
class Types:
    def __init__(s, c, Q):
        pos = lambda q: [sum(Q[m, j]*ax(q[j], j) for j in range(3))+c[m] for m in range(3)]
        def dist(q): X_ = pos(q); return X_
        X_ = pos(C); s.inn = np.logical_and.reduce([(X_[m] > 0) & (X_[m] < L[m]) for m in range(3)]); s.fc = s.inn & ~bx; s.ty = []; s.xd = []
        for i in range(3):
            t = np.ones(SH[i], np.int8); lo, hi = s.fc[sl(i, slice(None, -1))], s.fc[sl(i, slice(1, None))]; m = sl(i, slice(1, -1)); t[m] = np.where(lo & hi, 0, 1); b = np.zeros(SH[i], bool); b[m] = bx[sl(i, slice(None, -1))] | bx[sl(i, slice(1, None))]; t[b] = 2
            Y = pos(P[i]); F = []; un = t == 0
            for j in range(3):                                                      # unknown nodes whose neighbour across the line lies beyond a wall: speed falls in a straight line to nought at the wall
                if j == i: continue
                hh = np.diff(P[i][j])
                for sg in (1, -1):
                    g = np.full(SH[i], np.inf)
                    for m in range(3):
                        v = sg*Q[m, j]
                        if abs(v) > 1e-9: g = np.minimum(g, ((L[m] if v > 0 else 0)-Y[m])/v)
                    nx = np.r_[hh, np.inf] if sg > 0 else np.r_[np.inf, hh]; g = np.maximum(g, 0); w = un & (g < ax(nx, j)); idx = np.nonzero(w); F.append((idx, j, sg, g[idx], nx[idx[j]]))
            xd = np.zeros(SH[i])
            for idx, j, sg, g_, hh_ in F: A = np.prod([D[i][m][idx[m]] for m in range(3) if m != j], 0); xd[idx] += A*(1/np.maximum(g_, .02*hh_)-1/hh_)                                  # wall value nought at its true distance along the line
            s.xd.append(xd); s.ty.append(t)
        s.free_face = [np.zeros(SH[i], bool) for i in range(3)]
        for i in range(3): s.free_face[i][sl(i, slice(1, -1))] = s.fc[sl(i, slice(None, -1))] & s.fc[sl(i, slice(1, None))]
    def put(s, u, R):
        for i in range(3): u[i][s.ty[i] == 1] = 0; b = s.ty[i] == 2; u[i][b] = R[i][b]
def grad(p, i): g = np.zeros(SH[i]); g[sl(i, slice(1, -1))] = np.diff(p, axis=i)/ax(dC[i], i); return g
def div(u): return sum(np.diff(u[i], axis=i)*(ax(h[(i+1) % 3], (i+1) % 3)*ax(h[(i+2) % 3], (i+2) % 3)) for i in range(3))
def carryN(u, V, w):
    W = rigid(V, w); r = [u[i]-W[i] for i in range(3)] if carry else [-W[i] for i in range(3)]; N = []
    for i in range(3): o = (i, (i+1) % 3, (i+2) % 3); tr = lambda q: q.transpose(o); m = np.zeros(SH[i]); conv(tr(u[i]), tr(r[i]), tr(r[o[1]]), tr(r[o[2]]), tr(u[o[1]]), tr(u[o[2]]), w[o[1]], w[o[2]], tr(m), h[o[0]], h[o[1]], h[o[2]], D[i][i]); N.append(m)
    return N
lnk = [[np.diff(P[i][j]) for j in range(3)] for i in range(3)]; VB = 8*np.prod(H)
def reaction(Ty, u, p, R, acc):
    """force, turning load about the centre (box axes): outside on fluid through the body; acc(x) = speeding up of the body's points"""
    F = np.zeros(3); Tq = 2*VB*R[1]
    for i in range(3):
        f, *m = pull(R[0][i], u[i], Ty.ty[i], *D[i], *lnk[i], *P[i], i); F[i] += f; e = np.eye(3)[i]; Tq += np.cross(np.array(m), e)
        j, k = (i+1) % 3, (i+2) % 3; A = ax(h[j]*box1[j], j)*ax(h[k]*box1[k], k)
        for sg in (1, -1):
            c = np.argmin(abs(X[i]-sg*H[i])); q = c if sg > 0 else c-1; ps = p[sl(i, slice(q, q+1))]; hf = h[i][q]/2; x = [None]*3; x[i] = sg*H[i]*np.ones_like(ps); x[j] = ax(C[j], j)+0*ps; x[k] = ax(C[k], k)+0*ps
            f = A*(sg*ps+rho*hf*acc(x)[i]); F[i] += f.sum(); Tq += np.cross([(f*x[m]).sum() for m in range(3)], e)
    return F, Tq
nit = [0, 0, 0]
def flow(Ty, c0, b0, V, w, acc, u, p, its):
    """one step: rho c0 u + grad p - lap u = b0 (per volume), div u = 0: conjugate gradients on the pressure (preconditioner: cm / Laplace + viscosity), at most its rounds; ends with a projection"""
    R = rigid(V, w); cm = rho*c0; us = [x.copy() for x in u]; Ty.put(us, R); bs, dg, mk = [], [], [q == 0 for q in Ty.ty]
    for i in range(3): vi = ax(D[i][0], 0)*ax(D[i][1], 1)*ax(D[i][2], 2); b = b0[i]*vi; g = np.ones(SH[i]); bnd(R[i], us[i], b, g, Ty.ty[i], Ty.xd[i], cm, *D[i], *lnk[i], i); bs.append(b*mk[i]); dg.append(g)
    def inv(f, x0, tl):
        o = []
        for i in range(3): x, k = pcg(f[i], x0[i], lambda v, y: amul(v, y, Ty.ty[i], Ty.xd[i], cm, *D[i], *lnk[i], i), lambda r: r/dg[i], tl); nit[0] += k; o.append(x)
        return o
    vf = vol[Ty.fc].sum(); mean0 = lambda r: Ty.fc*(r-vol*(r.sum()/vf)); gv = lambda q: [np.where(mk[i], grad(q, i), 0)*VI[i] for i in range(3)]
    def lapinv(r): x, k = pcg(r, np.zeros(nn), lambda v, y: lapp(v, y, Ty.fc, *h, *dC), lambda r: fast(r)*Ty.fc, PT); nit[1] += k; return x
    g = gv(p); ui = inv([bs[i]-g[i] for i in range(3)], [us[i]*mk[i] for i in range(3)], tol); us = [np.where(mk[i], ui[i], us[i]) for i in range(3)]; r = mean0(-div(us)*Ty.fc); M = lambda r: cm*lapinv(r)+r/vol*Ty.fc; z = M(r); d = z; rz = (r*z).sum(); ref = np.sqrt(abs(rz)); n0 = max(ref, 1e-300); en = sum(float((us[i]*us[i]*VI[i]).sum()) for i in range(3))*max(cm, 1.)
    for q in range(its-1):
        if rz <= STOP**2*en: break
        v = inv(gv(d), [np.zeros(x) for x in SH], INN); Sd = mean0(-div(v)*Ty.fc); al = rz/(d*Sd).sum(); p = p+al*d; us = [us[i]-al*v[i] for i in range(3)]; r = r-al*Sd; z = M(r); rn = (r*z).sum(); d = z+rn/rz*d; rz = rn; nit[2] += 1
    phi = lapinv(r); us = [us[i]-np.where(Ty.free_face[i], grad(phi, i), 0) for i in range(3)]; p = p+Ty.fc*(cm*phi+r/vol); p = p-Ty.fc*((p*vol)[Ty.fc].sum()/vf); return us, p, reaction(Ty, us, p, (R, w), acc)
VI = [ax(D[i][0], 0)*ax(D[i][1], 1)*ax(D[i][2], 2) for i in range(3)]; STOP, INN, PT = fl('stop'), 1e-4, 1e-4
t0 = time.time(); t = 0.; dto = None; z3 = np.zeros(3); u = [np.zeros(s) for s in SH]; p = np.zeros(nn); hist = [(u, None, z3, z3)]; rows = []; tick = fl('out'); dt = fl('first') if a['start'] == 'sudden' else dtm; J = [np.zeros(6)]*3; Jh = J; pp = p; k = 0; Rm = None
c, Q = S['pose'](0.) if not free else (S['c0'].copy(), S['Q0'].copy()); print('cells', nn, np.prod(nn), a, flush=True)
if free: Mb, Ib = S['mass'], S['inertia']; V = z3; w = z3; vo = (z3, z3); RESP = {}
if a['grid']: np.savez(a['grid'], X0=X[0], X1=X[1], X2=X[2]); print('grid kept', nn, [float(np.diff(x).min()) for x in X]); sys.exit()
@nb.njit(**par)
def both(u, v, R, ty, xd, cm, Dx, Dy, Dz, lx, ly, lz, o):
    """cm u v + slopes of u : slopes of v over the unknown nodes, u and v both with the body's speed R at its wall"""
    s = 0.
    for i in nb.prange(1, u.shape[0]-1):
        q_ = 0.
        for j in range(1, u.shape[1]-1):
            for k in range(1, u.shape[2]-1):
                if ty[i, j, k] != 0: continue
                ax_, ay, az = Dy[j]*Dz[k], Dx[i]*Dz[k], Dx[i]*Dy[j]; a_, b_ = u[i, j, k], v[i, j, k]; q_ += (cm*ax_*Dx[i]+xd[i, j, k])*a_*b_
                for (ii, jj, kk, w, q) in ((i-1, j, k, ax_/lx[i-1], 0), (i+1, j, k, ax_/lx[i], 0), (i, j-1, k, ay/ly[j-1], 1), (i, j+1, k, ay/ly[j], 1), (i, j, k-1, az/lz[k-1], 2), (i, j, k+1, az/lz[k], 2)):
                    t = ty[ii, jj, kk]
                    if t == 0: q_ += w/2*(a_-u[ii, jj, kk])*(b_-v[ii, jj, kk])
                    elif t == 2 and q != o: r = (R[ii, jj, kk]+R[i, j, k])/2; q_ += 2*w*(a_-r)*(b_-r)
                    elif t == 2: r = R[ii, jj, kk]; q_ += w*(a_-r)*(b_-r)
                    else: q_ += w*a_*b_
        s += q_
    return s
def wallcells(R, S, cm):
    """the half cells of matter that ride on the body's faces"""
    o = 0.
    for i in range(3):
        j, k = (i+1) % 3, (i+2) % 3; A = ax(h[j]*box1[j], j)*ax(h[k]*box1[k], k)
        for sg in (1, -1): f = np.argmin(abs(X[i]-sg*H[i])); q = f if sg > 0 else f-1; o += cm*h[i][q]/2*float((A*R[i][sl(i, slice(f, f+1))]*S[i][sl(i, slice(f, f+1))]).sum())
    return o
def placed(e, ew, Ty, cm, c, Q, F, name):
    """sum over places of cm e.ew + slopes of e : slopes of ew (e, ew: form less exact, flow and push alone): shares of the force error"""
    BO = ['edge<.1', 'edge.1-.25', 'edge.25-.5', 'face middle']; T = {k_: 0. for k_ in BO}; more = {'body<.03': 0., 'body.03-.1': 0., 'body.1-.3': 0., 'body.3-.5': 0., 'open': 0., 'wall<.1': 0., 'wall.1-.3': 0., 'wall.3-.5': 0.}; tot = 0.; mass = 0.; side = {'front': 0., 'back': 0., 'sides': 0.}
    for i in range(3):
        y = np.zeros(SH[i]); amul(ew[i], y, Ty.ty[i], Ty.xd[i], cm, *D[i], *lnk[i], i); q = e[i]*y*(Ty.ty[i] == 0); tot += q.sum(); mass += (cm*e[i]*ew[i]*VI[i]*(Ty.ty[i] == 0)).sum(); G = np.meshgrid(*P[i], indexing='ij'); E_ = [abs(G[j])-H[j] for j in range(3)]; pos = [np.maximum(v, 0) for v in E_]; r = np.sqrt(sum(v**2 for v in pos))
        de = np.minimum.reduce([np.sqrt(E_[(l+1) % 3]**2+E_[(l+2) % 3]**2+pos[l]**2) for l in range(3)]); Y_ = [sum(Q[m, j]*G[j] for j in range(3))+c[m] for m in range(3)]; dw = np.minimum.reduce([np.minimum(Y_[m], L[m]-Y_[m]) for m in range(3)]); b_ = (r <= .5) & (r <= dw); w_ = ~b_ & (dw <= .5); o_ = ~b_ & ~w_
        for k_, l0, l1 in zip(BO, (0, .1, .25, .5), (.1, .25, .5, 99)): T[k_] += q[b_ & (de >= l0) & (de < l1)].sum()
        for k_, l0, l1 in (('body<.03', 0, .03), ('body.03-.1', .03, .1), ('body.1-.3', .1, .3), ('body.3-.5', .3, .51)): more[k_] += q[b_ & (r >= l0) & (r < l1)].sum()
        for k_, l0, l1 in (('wall<.1', -1, .1), ('wall.1-.3', .1, .3), ('wall.3-.5', .3, .51)): more[k_] += q[w_ & (dw >= l0) & (dw < l1)].sum()
        more['open'] += q[o_].sum(); side['front'] += q[b_ & (G[0] > H[0])].sum(); side['back'] += q[b_ & (G[0] < -H[0])].sum(); side['sides'] += q[b_ & (abs(G[0]) <= H[0])].sum()
    o = dict(total=tot, mass=mass, near_body_by_edge=T, by_way=more, by_side=side); print('MAP', name, 'sum over places %.3f (mass part %.3f)' % (tot, mass), {k_: float(round(v/F*100, 2)) for k_, v in {**T, **more, **side}.items()}, '% of the exact force', flush=True); return o
if a['solve']:                                                                    # one exact step from a given old flow, and the push alone; against the form's own two flows of the same step
    out_ = {}
    for fn in a['solve'].split(','):
        z_ = np.load(fn); tm = float(z_['t']); g_ = float(z_['g']); c, Q = S['pose'](tm); assert abs(np.array(c)-z_['c']).max() < 1e-9; vv, ww = z_['V'][:3], z_['V'][3:]; Vn, wn = Q.T@vv, Q.T@ww; Ty = Types(c, Q); c0 = 1/g_; get = lambda k_: [z_['%s%d' % (k_, i)].astype(float) for i in range(3)]; old, uh, wh = get('old'), get('uh'), get('wh'); Fo = float(np.r_[Q@np.zeros(3), 0][0]); nil = lambda x: [0*(x[0]+x[1]+x[2]) for i in range(3)]
        push = lambda x: [c0*(Vn[i]+wn[(i+1) % 3]*x[(i+2) % 3]-wn[(i+2) % 3]*x[(i+1) % 3]) for i in range(3)]; z0_ = lambda: [np.zeros(q) for q in SH]
        u, _, (F1, T1) = flow(Ty, c0, [rho*c0*q for q in old], Vn, wn, nil, [q.copy() for q in old], np.zeros(nn), IT); w, _, (F2, T2) = flow(Ty, c0, z0_(), Vn, wn, push, z0_(), np.zeros(nn), IT)
        ex = float(np.r_[Q@F1, Q@T1]@z_['V']); fo = float(z_['F']@z_['V']); ex2 = float(np.r_[Q@F2, Q@T2]@z_['V']); fo2 = float(z_['S']); print('SOLVE', fn, 't %.4f g %.5f form %.3f exact %.3f read-out %.3f (%.2f %%) | push alone form %.2f exact %.2f' % (tm, g_, fo, ex, fo-ex, 100*(fo/ex-1), fo2, ex2), round(time.time()-t00), 's', flush=True)
        vf_ = vol[Ty.fc].sum()
        def kept(q):                                                          # the sampled flow made volume-keeping on these nodes (smallest change), the body's own speed left alone
            q = [np.where(Ty.ty[i] == 1, 0, q[i]) for i in range(3)]; e_ = -div(q)*Ty.fc; e_ = Ty.fc*(e_-vol*(e_.sum()/vf_)); x_, _k = pcg(e_, np.zeros(nn), lambda v, y: lapp(v, y, Ty.fc, *h, *dC), lambda r: fast(r)*Ty.fc, 1e-6); return [q[i]-np.where(Ty.free_face[i], grad(x_, i), 0) for i in range(3)]
        for q in (uh, wh):
            b4 = [v.copy() for v in q]; q[:] = kept(q); print('SOLVE sampled flow made volume-keeping: energy of the change over energy %.2e' % (sum(float(((q[i]-b4[i])**2*VI[i]*(Ty.ty[i] == 0)).sum()) for i in range(3))/sum(float((q[i]**2*VI[i]*(Ty.ty[i] == 0)).sum()) for i in range(3))), flush=True)
        Rb_ = rigid(Vn, wn); cm = rho*c0; ah = lambda p_, q_: sum(both(p_[i], q_[i], Rb_[i], Ty.ty[i], Ty.xd[i], cm, *D[i], *lnk[i], i) for i in range(3))+wallcells(Rb_, Rb_, cm); mh = lambda q_: sum(float((cm*old[i]*q_[i]*VI[i]*(Ty.ty[i] == 0)).sum()) for i in range(3))+wallcells(Rb_, Rb_, cm)
        same = dict(exact=ah(u, w)-mh(w), form=ah(uh, wh)-mh(wh), push_form=ah(wh, wh), push_exact=ah(w, w)); print('SOLVE same sums on these nodes: exact %.3f form %.3f read-out %.3f | push alone form %.2f exact %.2f' % (same['exact'], same['form'], same['form']-same['exact'], same['push_form'], same['push_exact']), 'div of the form, old', [round(float(np.sqrt(((div(q)**2/vol)*Ty.fc).sum())), 4) for q in (uh, wh, old, u)], flush=True)
        for i in range(3):
            for q in (uh, wh): q[i] = np.where(Ty.ty[i] == 0, q[i], 0)
        o = placed([uh[i]-np.where(Ty.ty[i] == 0, u[i], 0) for i in range(3)], [wh[i]-np.where(Ty.ty[i] == 0, w[i], 0) for i in range(3)], Ty, rho*c0, c, Q, ex, fn); 
        e_ = [uh[i]-np.where(Ty.ty[i] == 0, u[i], 0) for i in range(3)]
        if 'e1_' in globals():                                              # the first solve's error goes doubled into what the last one holds: its share of the step's force (1/4 of the last), the way it is carried in between left out
            hd = {}
            for nm_, w2_ in (('exact answer', w), ('form answer', wh)): hd[nm_] = -.25*sum(float((rho*c0*2*e1_[i]*w2_[i]*VI[i]*(Ty.ty[i] == 0)).sum()) for i in range(3))
            print('HANDED ON to the step force', {k_: round(v, 2) for k_, v in hd.items()}, '%% of the last exact force %.2f' % (100*hd['exact answer']/ex), flush=True); o['handed'] = hd
        e1_ = e_
        if a['cure']:
            import cure, lean; e_ = [uh[i]-np.where(Ty.ty[i] == 0, u[i], 0) for i in range(3)]; w_ = [wh[i]-np.where(Ty.ty[i] == 0, w[i], 0) for i in range(3)]; L_ = lean.lengths(1., rho/.01875, 1., 4., 1/16); o['cure'] = cure.run(a['cure'], lean.Box(c, H, Q), lean.Room((0, 0, 0), L), Q, H, fl('deep'), L_, P, Ty, D, lnk, rho*c0, e_, w_, old, w, ex, fn)
        out_[fn] = dict(o, same=same, form=fo, exact=ex, push_form=fo2, push_exact=ex2); json.dump(out_, open(sys.argv[1].replace('.npz', '.json'), 'w'), default=float)
    sys.exit()
if a['init']:                                                                     # start from a given flow on these nodes (told motion only): made volume-keeping once, without a force
    z_ = np.load(a['init']); t = float(z_['t']); c, Q = S['pose'](t); vv, ww = S['rate'](t); Vn, wn = Q.T@vv, Q.T@ww; Ty = Types(c, Q); u0_ = [z_['u%d' % i].astype(float) for i in range(3)]; assert all(u0_[i].shape == SH[i] for i in range(3)); nil = lambda x: [0*(x[0]+x[1]+x[2]) for i in range(3)]
    u, _, _ = flow(Ty, 1e7, [rho*1e7*q for q in u0_], Vn, wn, nil, [q.copy() for q in u0_], np.zeros(nn), IT); hist = [(u, carryN(u, Vn, wn), Vn, wn)]; dt = fl('first'); p = np.zeros(nn)
    print('start from', a['init'], 't', t, 'changed by', [float(np.sqrt((((u[i]-u0_[i])**2)*VI[i]*Ty.free_face[i]).sum())) for i in range(3)], 'energy', rho/2*sum(float((u[i]**2*VI[i]*Ty.free_face[i]).sum()) for i in range(3)), flush=True)
skew = lambda w: np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
while t < T-1e-12:
    nx = (np.floor(t/tick+1e-9)+1)*tick; rem = nx-t; d = rem/np.ceil(rem/min(dt, dtm)-1e-9); tn = t+d
    if dto is None: c0, c1, c2, e = 1/d, -1/d, 0., 0.
    else: q = d/dto; c0 = (1+2*q)/(1+q)/d; c1 = -(1+q)/d; c2 = q*q/(1+q)/d; e = q
    u1, N1, V1, w1 = hist[-1]; u2, N2, V2, w2 = hist[-2] if len(hist) > 1 else hist[-1]; c3 = g = 0.; u3, N3, V3, w3 = hist[-3] if len(hist) > 2 else hist[0]
    if a['order'] == '3':                                                           # third order, equal steps, from rest (all earlier values nought): stable for pure sweeping, which second order is not
        assert dto is None or abs(d-dto) < 1e-9*d, 'equal steps only'; c0, c1, c2, c3, e, g = 11/6/d, -3/d, 1.5/d, -1/3/d, 2., 1.
    if free:
        Vr, Vr2 = V1+e/2*(V1-V2), w1+min(e, 1)/2*(w1-w2); c = c+d*(Q@(V1+min(e, 1)/2*(V1-V2))) ; Q = Q@expm(d*skew(Vr2)); Vn, wn = V1+e*(V1-V2)-g*(V2-V3), w1+e*(w1-w2)-g*(w2-w3)
    else: c, Q = S['pose'](tn); vv, ww = S['rate'](tn); Vn, wn = Q.T@vv, Q.T@ww
    Ty = Types(c, Q); assert not any(Ty.fc[sl(i, q)].any() for i in range(3) for q in (0, -1)), 'room beyond the grid'
    if N1 is None: N1 = N2 = [np.zeros(s) for s in SH]; hist[0] = (u1, N1, V1, w1); N3 = N1
    b0 = [-rho*(c1*u1[i]+c2*u2[i]+c3*u3[i]+N1[i]+e*(N1[i]-N2[i])-g*(N2[i]-N3[i])) for i in range(3)]
    def acc_(Vn, wn):
        A0 = c0*Vn+c1*V1+c2*V2+c3*V3+np.cross(wn, Vn); al = c0*wn+c1*w1+c2*w2+c3*w3; return lambda x: [A0[i]+al[(i+1) % 3]*x[(i+2) % 3]-al[(i+2) % 3]*x[(i+1) % 3]+wn[i]*(wn[0]*x[0]+wn[1]*x[1]+wn[2]*x[2])-(wn@wn)*x[i] for i in range(3)]
    gu = [u1[i]+e*(u1[i]-u2[i]) for i in range(3)]
    if not free: u, pn, (F, Tq) = flow(Ty, c0, b0, Vn, wn, acc_(Vn, wn), gu, p, IT)
    else:
        if dto is None or abs(d-dto) > 1e-9 or 'R' not in RESP or k % 40 == 0:
            RR = np.zeros((6, 6))
            for m in range(6): E6 = np.eye(6)[m]; al, A0 = E6[3:]*c0, E6[:3]*c0; _, _, f6 = flow(Ty, c0, [np.zeros(s) for s in SH], E6[:3], E6[3:], lambda x: [A0[i]+al[(i+1) % 3]*x[(i+2) % 3]-al[(i+2) % 3]*x[(i+1) % 3] for i in range(3)], [np.zeros(s) for s in SH], np.zeros(nn), IT); RR[:, m] = np.r_[f6]
            RESP['R'] = RR
        MM = np.zeros((6, 6)); MM[:3, :3] = Mb*np.eye(3); MM[3:, 3:] = np.diag(Ib); fo, to = S['load'](tn); fo, to = Q.T@fo, Q.T@to; pn = p; u = gu
        for r_ in range(int(a['fit'])):
            u, pn, (F, Tq) = flow(Ty, c0, b0, Vn, wn, acc_(Vn, wn), u, pn, IT); res = np.r_[fo-F-Mb*(c0*Vn+c1*V1+c2*V2+c3*V3+np.cross(wn, Vn)), to-Tq-Ib*(c0*wn+c1*w1+c2*w2+c3*w3)-np.cross(wn, Ib*wn)]; dl = np.linalg.solve(RESP['R']+c0*MM, res); Vn, wn = Vn+dl[:3], wn+dl[3:]
        F = F+RESP['R'][:3]@dl; Tq = Tq+RESP['R'][3:]@dl
    N = carryN(u, Vn, wn); hist = hist[-2:]+[(u, N, Vn, wn)]; p = pn; dto = d; t = tn; k += 1; G = np.r_[Q@F, Q@Tq]; Jn = (G-c1*Jh[-1]-c2*Jh[-2]-c3*Jh[-3])/c0; Jh = Jh[-2:]+[Jn]; dt = min(d*1.3, dtm) if dt < dtm else dt
    if abs(t-round(t/tick)*tick) < 1e-9 or k < 3:
        K = rho/2*sum(float((u[i]**2*(ax(D[i][0], 0)*ax(D[i][1], 1)*ax(D[i][2], 2))*Ty.free_face[i]).sum()) for i in range(3)); rows.append(np.r_[t, G, Jn, c, Q.ravel(), Q@Vn, Q@wn, K]); np.savez(sys.argv[1], args=json.dumps(a), rows=np.array(rows), cells=np.array(nn), sec=time.time()-t0, steps=k)
        print('%.3f F %s T %s V %s w %s K %.4f | %d %s sec %.0f' % (t, np.round(G[:3], 4), np.round(G[3:], 4), np.round(Q@Vn, 4), np.round(Q@wn, 4), K, k, nit, time.time()-t0), flush=True)
    if fl('save') and abs(t/fl('save')-round(t/fl('save'))) < 1e-7:
        from scipy.interpolate import RegularGridInterpolator as RG; from scenes import planes
        Xq = planes(c, H, L); y = (Xq-c)@Q; uq = np.zeros_like(Xq)
        for i in range(3): uq += RG(P[i], u[i], bounds_error=False, fill_value=0.)(y)[:, None]*Q[:, i]
        np.savez(sys.argv[1].replace('.npz', '_flow%03d.npz' % round(100*t)), X=Xq.astype('f4'), u=uq.astype('f4'), t=t)
    if a['full'] and min(abs(t-float(q)) for q in a['full'].split(',')) < 1e-7:              # the whole flow, on its own staggered nodes, body axes
        np.savez(sys.argv[1].replace('.npz', '_full%05d.npz' % round(1e5*t+1e-6)), u0=u[0].astype('f4'), u1=u[1].astype('f4'), u2=u[2].astype('f4'), X0=X[0], X1=X[1], X2=X[2], c=c, Q=Q, V=Vn, w=wn, t=t, G=G, half=H, room=L)
    if fl('halt') and abs(t-fl('halt')) < 1e-9: dto = None; dt = fl('first')
    if not np.isfinite(F[0]): print('blew up'); break
