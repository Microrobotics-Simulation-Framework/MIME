"""One step of the rule frozen in the plane code: a row of pieces, each one solve, each treated alike. A plain piece B of length a: go on
for a with the flow that follows the last solve, solve there with density / a; the solved flow goes on. A mirrored piece M: go on to its middle, solve
with density / (a/2); 2 x the solved flow - the old one goes on. Force of the step: the solves' forces by their shares. The row M.75,B.25 is the older rule."""
import copy
import time

import numpy as np
import scipy.sparse as sp

import quick
import travel

Base = quick.use()
import lean  # noqa: E402


def moved(b, V, t):
    return b.at(b.c + t * V[:3], travel.spin(t * V[3:]) @ b.R)


ROW = "B.05,M.45,M.45,B.05"


def pieces(row):
    """'B.05,M.45,..' -> [(kind, share of the step)]; the shares make one step and the last piece is plain."""
    P = [(z[0], float(z[1:])) for z in row.split(",")]
    assert abs(sum(a for _, a in P) - 1) < 1e-12 and P[-1][0] == "B" and all(k in "MB" for k, _ in P)
    return P


def spans(row, t):
    """length of time each solve stands for (its weight is density / this), and the ways from solve to solve."""
    L = [a * t for _, a in row]
    G = [a / 2 if k == "M" else a for (k, _), a in zip(row, L)]
    return G, [G[0]] + [L[i - 1] - G[i - 1] + G[i] for i in range(1, len(L))]


class March(Base):
    def __init__(self, *a, row=ROW, follow="pull", order=4, **k):
        super().__init__(*a, carry="way", **k)
        self.order = order
        self.row, self.follow = pieces(row), follow

    # what the matter around the solid holds, and the flow along which it is asked back
    def blend(self, parts, way):
        """sum of factor x flow, each brought to where the solid is now; the solid's speed is that of the way."""
        room = self.room

        def flow(X, t):
            body, V = way.at(t)
            u = V[:3] + np.cross(V[3:], X - body.c)
            i = body.inside(X)
            f = ~i & (room.ball.inside(X) if room.round else np.all((X >= room.lo) & (X <= room.hi), 1))
            u[~i & ~f] = 0.0
            if f.any():
                u[f] = 0.0
                for a, S, x, Y in parts:
                    if self.follow == "numbers":        # control only: wrong (R7CRR), the old numbers with the solid moved on
                        S = copy.copy(S)
                        S.body = body
                        u[f] += a * S.look(X[f], np.concatenate([x[:-6], V]))
                    elif self.follow == "lift":
                        u[f] += a * S.lifted(X[f], x, body, V)
                    else:
                        u[f] += a * S.pulled(X[f], x, Y, body, V)
            return u
        return flow

    def stage(self, body, g, held, bits, V=None, F=None):
        """one solve of weight density / g at the pose `body`. held: [(share, material, way back)]: what is held against is the sum."""
        t0 = time.time()

        def source(X):
            u, off, sq = 0.0, np.zeros(len(X), bool), []
            for a, mat, way in held:
                Y = way(X)
                v = mat.holds["speed"](Y)
                off = off | ~mat.where(Y)
                sq.append((v * v).sum(1))
                u = u + a * v
            return u, np.stack([off.astype(float), *sq], 1)
        self.source = source
        new = lean.Space(self.room, body, **self.arg)
        al, ab = self.rho / g, (self.rho + self.extra) / g
        K, M, r, MB, _, sq = self.assemble(new, self.space, self.x)
        nf = new.nf
        t1 = time.time()
        A = sp.csr_matrix(self.mu * K + al * M)
        KR = A[:nf][:, nf:].toarray()
        KK = A[nf:][:, nf:].toarray()
        KK = KK + np.triu(KK, 1).T
        Y = self.solve(new, A, np.concatenate([al * r[:nf, None], -KR], 1))
        S = KK + KR.T @ Y[:, 1:]
        push = al * r[nf:] - KR.T @ Y[:, 0]
        E = body.inertia()
        gb = ab * bits.momentum(body.vol, E)
        if V is None:
            V = np.linalg.solve(S + ab * MB, np.asarray(F, float) + push + gb)
        V = np.asarray(V, float)
        x = np.concatenate([Y[:, 0] + Y[:, 1:] @ V, V])
        carried = .5 * self.rho * self.tally            # energy of motion each old flow brought here
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        fluid = S @ V - push
        total = fluid + ab * (MB @ V) - gb
        m, rb = sym(M), self.rho + self.extra
        diff = travel.Bits(V[:3] - bits.a, travel.hat(V[3:]) - bits.M)
        q = dict(V=V.tolist(), fluid=fluid.tolist(), total=total.tolist(), S=S.tolist(), loss=self.mu * sym(K), K=.5 * self.rho * m, Kwas=.5 * self.rho * sq, Kcarried=carried.tolist(),
                 lost=.5 * self.rho * (m + sq - 2 * float(r @ x)) + rb * diff.energy(body.vol, E), Kb=float(rb * travel.Bits.rigid(V).energy(body.vol, E)), Kbwas=float(rb * bits.energy(body.vol, E)),
                 mirror=.5 * self.rho * (4 * m - 4 * float(r @ x) + sq))
        q = {**self.info, **q, "t_setup": t1 - t0}
        return new, x, Y[:, 1:], q

    def go(self, t, told=None, F=None):
        """one step of length t: a row of pieces, each one solve. told: time since the step's start -> (pose, six speeds); else free, under the
        load F (six numbers, or a function of the time since the step's start). Every number that is mirrored, blended or read is treated alike."""
        s0, x0, y0 = self.space, self.x, self.y
        V, held = x0[-6:], self.fluid(s0, x0)           # speed that goes on; what the matter holds
        bits, body = travel.Bits.rigid(V), s0.body
        parts = [(1., s0, x0, y0)]                      # the flow that goes on
        Kr = .5 * self.rho * self.last                  # its energy of motion
        now, out = 0., []
        for (kind, share), g, d in zip(self.row, *spans(self.row, t)):
            now += d
            q = told(now)[0] if told else moved(body, V, d)
            flow = self.blend(parts, travel.Told(body, q, d))
            way = lambda X, flow=flow, d=d: travel.back(X, flow, d, self.sub, self.order)
            bits, body = bits.turned(q.R @ body.R.T), q
            s, x, y, a = self.stage(q, g, [(1., held, way)], bits, told(now)[1] if told else None, F(now) if callable(F) else F)
            here = self.fluid(s, x)
            a.update(T=[a["Kcarried"][0] - Kr], kind=kind, share=share, when=now, g=g)
            if kind == "M":                             # on with 2 x the solved - the old
                was = held
                held = travel.Material(here.where, dict(speed=lambda Y, here=here, was=was, way=way: 2 * here.holds["speed"](Y) - was.holds["speed"](way(Y))))
                bits, V, Kr = bits.mirror(x[-6:]), 2 * x[-6:] - V, a["mirror"]
                parts = [(2., s, x, y)] + [(-c, *z) for c, *z in parts]
            else:
                held, bits, V, Kr = here, travel.Bits.rigid(x[-6:]), x[-6:], a["K"]
                parts = [(1., s, x, y)]
            out.append(a)
        self.last, self.lost, self.al = 2 * a["K"] / self.rho if self.rho else 0.0, a["loss"], self.rho / g
        self.space, self.x, self.y, self.body = s, x, y, q
        return out

    def rest(self, body, V):
        """the slow flow round a solid with speed V: a start."""
        rho, extra, self.rho, self.extra = self.rho, self.extra, 0.0, 0.0
        q = self.step(body, None, V=V)
        self.rho, self.extra = rho, extra
        return q
