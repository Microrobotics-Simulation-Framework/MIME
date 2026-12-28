"""plane box 1.5 x 1 carried along x at speed 1 through viscous fluid (viscosity 1) in a room, upper half only (mirror line y=0).
Staggered grid fitted to the box; its lines ride with the box and stretch to the end walls (ride=0) or ride rigidly, end walls far (ride=1).
s=1 full equations, s=0 without self-carrying: second-order steps, carrying speed extrapolated, all else implicit, pressure and speed together.
rule=1: old flow left standing in the room, box speed where the box was, one implicit step.   python box.py OUT key=value"""
import sys, json, time, numpy as np, scipy.sparse as sp
from scipy.interpolate import PchipInterpolator
a = dict(rho='1000', s='1', rule='0', dt='.005', T='.6', x0='1.6', room='5', H='2', ride='0', d0='.001', nl='40', nt='50', nyb='30', nyt='50', start='slow', solver='mkl', skip='1')
for z in sys.argv[2:]: k, v = z.split('='); a[k] = v
rho, s, dt, T, x0, Lx, H, d0 = (float(a[k]) for k in ('rho', 's', 'dt', 'T', 'x0', 'room', 'H', 'd0')); rule, ride = a['rule'] == '1', a['ride'] == '1'; nl, nt, nyb, nyt = (int(a[k]) for k in ('nl', 'nt', 'nyb', 'nyt')); mu, U, bl, bh = 1., 1., 1.5, .5
from scipy.optimize import brentq
def one(L, n, d):           # n cells on length L, first about d at 0, growing
    if d*n >= L: return np.linspace(0, L, n+1)
    b = brentq(lambda b: L*np.expm1(b/n)/np.expm1(b)-d, 1e-8, 60); return L*np.expm1(b*np.arange(n+1)/n)/np.expm1(b)
def two(L, n, d): m = one(L/2, n//2, d); return np.r_[m, L-m[-2::-1]]
yb = bh-one(bh, nyb, d0)[::-1]; yt = bh+two(H-bh, nyt, d0) if H < 5 else bh+one(H-bh, nyt, d0); Y = np.r_[yb, yt[1:]]; Y[0] = 0; bx = two(bl, nt, d0)
X00 = x0
def grid(xb): 
    if ride: l, rr = one(X00, nl, d0), one(Lx-X00-bl, nl, d0); return np.r_[xb-l[::-1], xb+bx[1:], xb+bl+rr[1:]]
    l, rr = two(xb, nl, d0), two(Lx-xb-bl, nl, d0); return np.r_[xb-l[::-1], xb+bx[1:], xb+bl+rr[1:]]
nx = 2*nl+nt; ny = nyb+nyt; ib, ie, jt = nl, nl+nt, nyb; dy = np.diff(Y); yc = (Y[1:]+Y[:-1])/2
nu_ = (nx+1)*ny; nv = nx*(ny+1); Iu = np.arange(nu_).reshape(nx+1, ny); Iv = nu_+np.arange(nv).reshape(nx, ny+1); Ip = nu_+nv+np.arange(nx*ny).reshape(nx, ny); NN = nu_+nv+nx*ny
su = np.zeros((nx+1, ny), bool); su[ib:ie+1, :jt] = True; sv = np.zeros((nx, ny+1), bool); sv[ib:ie, :jt+1] = True; sc = np.zeros((nx, ny), bool); sc[ib:ie, :jt] = True
fu = ~su; fu[0] = fu[-1] = False; fv = ~sv; fv[:, 0] = fv[:, -1] = False; fc = ~sc; fc[0, -1] = False
iu, ju = np.nonzero(fu); iv, jv = np.nonzero(fv); ic, jc = np.nonzero(fc)
def lin(ce, c1, c2, cw):    # second and first difference weights for distances (minus, plus)
    m, p = c1, c2; return (2/(m*(m+p)), 2/(p*(m+p))), (-p/(m*(m+p)), m/(p*(m+p)))
def system(X, al, us, vs, W, fr, fo_u, fo_v):
    """al u + (us-W) u_x + vs u_y - mu lap u + p_x = fo (already times density); fr = density on carrying"""
    dx = np.diff(X); xc = (X[1:]+X[:-1])/2; R, C, V = [], [], []; b = np.zeros(NN)
    def add(r, c, v): R.append(r); C.append(c); V.append(np.broadcast_to(v, r.shape).astype(float))
    for comp in (0, 1):
        i, j = (iu, ju) if comp == 0 else (iv, jv); I = Iu if comp == 0 else Iv; r = I[i, j]; diag = np.full(r.shape, al*1.)
        if comp == 0: xm, xp = X[i]-X[i-1], X[i+1]-X[i]; wx0 = wx1 = np.zeros(r.shape, bool); cu = us[i, j]*s-W[i]; cv = s*.25*(vs[i-1, j]+vs[i, j]+vs[i-1, j+1]+vs[i, j+1])
        else:
            wx0 = (i == 0) | sv[np.maximum(i-1, 0), j]; wx1 = (i == nx-1) | sv[np.minimum(i+1, nx-1), j]
            xm = np.where(wx0, xc[i]-X[i], xc[i]-xc[np.maximum(i-1, 0)]); xp = np.where(wx1, X[i+1]-xc[i], xc[np.minimum(i+1, nx-1)]-xc[i]); cu = s*.25*(us[i, j]+us[i+1, j]+us[i, j-1]+us[i+1, j-1])-.5*(W[i]+W[i+1]); cv = vs[i, j]*s
        if comp == 0:
            wy0 = (j == 0) | su[i, np.maximum(j-1, 0)]; wy1 = j == ny-1; sym = j == 0
            ym = np.where(wy0, yc[j]-Y[j], yc[j]-yc[np.maximum(j-1, 0)]); yp = np.where(wy1, Y[j+1]-yc[j], yc[np.minimum(j+1, ny-1)]-yc[j]); ym = np.where(sym, 2*ym, ym)
        else: wy0 = wy1 = sym = np.zeros(r.shape, bool); ym, yp = Y[j]-Y[j-1], Y[j+1]-Y[j]
        for m, p, w0, w1, c, dirx in ((xm, xp, wx0, wx1, cu, 1), (ym, yp, wy0, wy1, cv, 0)):
            (am, ap), (gm, gp) = lin(0, m, p, 0); em = -mu*am+fr*c*gm; ep = -mu*ap+fr*c*gp; diag = diag-(em+ep)
            wallv = U if comp == 0 and not dirx else 0.
            q0 = w0 & ~sym if not dirx else w0; b[r[q0]] -= em[q0]*wallv                              # box top (speed U); sides: v=0
            if not dirx: diag = diag+np.where(sym, em, 0)
            k = ~w0; add(r[k], (I[i[k]-1, j[k]] if dirx else I[i[k], j[k]-1]), em[k]); k = ~w1; add(r[k], (I[i[k]+1, j[k]] if dirx else I[i[k], j[k]+1]), ep[k])   # room walls: value 0
        add(r, r, diag); b[r] += (fo_u if comp == 0 else fo_v)[i, j]
        if comp == 0: g = 1/(xc[i]-xc[i-1]); add(r, Ip[i, j], g); add(r, Ip[i-1, j], -g)
        else: g = 1/(yc[j]-yc[j-1]); add(r, Ip[i, j], g); add(r, Ip[i, j-1], -g)
    r = Ip[ic, jc]; add(r, Iu[ic+1, jc], dy[jc]); add(r, Iu[ic, jc], -dy[jc]); add(r, Iv[ic, jc+1], dx[ic]); add(r, Iv[ic, jc], -dx[ic]); add(r, r, 0.)
    for r, v in ((Iu[~fu], np.where(su, U, 0.)[~fu]), (Iv[~fv], 0.), (Ip[~fc], 0.)): add(r, r, 1.); b[r] = v
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(NN, NN)), b
class Mkl:
    def __init__(o): import pypardiso; o.p = pypardiso.PyPardisoSolver(mtype=11)
    def __call__(o, A, b):
        A.sort_indices(); o.p.set_phase(12); o.p._call_pardiso(A, np.zeros((A.shape[0], 1)))      # matching depends on the numbers: full each time
        o.p.set_phase(33); x = 0*b; m = nu_+nv; o.err = 9.; S = abs(b[:m]).max()+1e-30
        for q in range(12):
            e = b-A@x; o.err = max(abs(e[:m]).max()/S, abs(e[m:]).max())
            if q and o.err < 1e-12: return x
            x = x+o.p._call_pardiso(A, np.asfortranarray(e.reshape(-1, 1)))[:, 0]
        if not o.err < 1e-9:                                    # small pivots were changed: the slow safe way
            from scipy.sparse.linalg import splu
            L = splu(A.tocsc()); x = L.solve(b); x += L.solve(b-A@x); e = b-A@x; o.err = max(abs(e[:m]).max()/S, abs(e[m:]).max()); o.back = getattr(o, 'back', 0)+1
        return x
if a['solver'] == 'mkl': solve = Mkl()
else:
    from scipy.sparse.linalg import splu
    def solve(A, b): return splu(A.tocsc()).solve(b)
def cut(x): return x[:nu_].reshape(nx+1, ny), x[nu_:nu_+nv].reshape(nx, ny+1), x[nu_+nv:].reshape(nx, ny)
def force(X, u, v, p):
    j = slice(0, jt); pr = 2*np.sum(dy[j]*(p[ie, j]-p[ib-1, j])); g = np.zeros(nx+1); dx = np.diff(X); g[:-1] += dx/2; g[1:] += dx/2; w = g[ib:ie+1].copy(); w[0] = dx[ib]/2; w[-1] = dx[ie-1]/2
    return pr+2*mu*np.sum(w*(U-u[ib:ie+1, jt])/(yc[jt]-Y[jt])), pr
def stand(X, xb, Xn, xbn, u, v):    # old flow at the new points, box speed where the box was
    xc, xn = (X[1:]+X[:-1])/2, (Xn[1:]+Xn[:-1])/2; un, vn = np.zeros_like(u), np.zeros_like(v)
    ins = lambda x: np.clip(x, X[0], X[-1])
    un[:, jt:] = PchipInterpolator(X, u[:, jt:], axis=0)(ins(Xn)); xe = np.r_[X[0], xc, X[-1]]; z = np.zeros((1, ny+1)); ve = np.r_[z, v, z]; vn[:, jt+1:] = PchipInterpolator(xe, ve[:, jt+1:], axis=0)(ins(xn))
    for lo, hi in ((0, ib), (ie, nx)):
        q = (Xn >= X[lo]) & (Xn <= X[hi]); un[q, :jt] = PchipInterpolator(X[lo:hi+1], u[lo:hi+1, :jt], axis=0)(Xn[q])
        q = (xn >= X[lo]) & (xn <= X[hi]); z = np.zeros((1, jt+1)); vn[q, :jt+1] = PchipInterpolator(np.r_[X[lo], xc[lo:hi], X[hi]], np.r_[z, v[lo:hi, :jt+1], z], axis=0)(xn[q])
    q = (Xn > xb) & (Xn < xb+bl); un[q, :jt] = U; return un, vn
X = grid(x0); Z = np.zeros((nx+1, ny)), np.zeros((nx, ny+1)); t0 = time.time(); W0 = np.zeros(nx+1); rows = []
A, b = system(X, 0., *Z, W0, 0., *Z); x = solve(A, b); u, v, p = cut(x); F0 = force(X, u, v, p)
print('slow flow force', F0, 'unknowns', NN, 'cells', nx, ny, 'smallest', dy.min(), np.diff(X).min(), 'widest', np.diff(X).max(), dy.max(), 'sec', round(time.time()-t0, 1), flush=True)
if a['start'] == 'rest': u, v = u*0, v*0; u[su] = U
uo, vo, Xo = u, v, X; n = int(round(T/dt))
for i in range(1, n+1):
    t = i*dt; Xn = grid(x0+U*t)
    if rule: fu_, fv_ = stand(X, x0+U*(t-dt), Xn, x0+U*t, u, v); A, b = system(Xn, rho/dt, *Z, W0, 0., rho/dt*fu_, rho/dt*fv_)
    elif i == 1: A, b = system(Xn, rho/dt, u, v, (Xn-X)/dt, rho, rho/dt*u, rho/dt*v)
    else: A, b = system(Xn, 1.5*rho/dt, 2*u-uo, 2*v-vo, (1.5*Xn-2*X+.5*Xo)/dt, rho, rho/dt*(2*u-.5*uo), rho/dt*(2*v-.5*vo))
    x = solve(A, b); uo, vo, Xo = u, v, X; u, v, p = cut(x); X = Xn; F = force(X, u, v, p); rows.append([t, *F, getattr(solve, 'err', 0.)])
    if i % max(1, n//12) == 0 or i == 1: print('%.4f %.3f %.3f' % (t, *F), 'max', round(abs(u).max(), 3), 'left %.0e' % rows[-1][3], 'sec', round(time.time()-t0), flush=True)
    if not abs(F[0]) < 1e9: break
print('safe-way solves', getattr(solve, 'back', 0))
json.dump(dict(args=a, F0=F0, rows=rows, unknowns=NN), open(sys.argv[1], 'w'))
