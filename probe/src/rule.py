"""One step of the time rule of seats/r7rul/RULE.md, with its one declared share e (0 < e <= 1), around any carried store.
e = 1: carry, one solve. e < 1: carry, solve, mirror, carry, solve. Two different weights and poses, the same symmetric matrix form."""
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


class March(Base):
    def __init__(self, *a, e=1.0, follow="pull", **k):
        super().__init__(*a, carry="way", **k)
        self.e, self.prev, self.follow = float(e), None, follow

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
                for n, (a, S, x) in enumerate(parts):
                    if self.follow == "numbers":        # control only: wrong (R7CRR), the old numbers with the solid moved on
                        S = copy.copy(S)
                        S.body = body
                        u[f] += a * S.look(X[f], np.concatenate([x[:-6], V]))
                    else:
                        u[f] += a * S.pulled(X[f], x, body, V)
            return u
        return flow

    def stage(self, body, g, held, flow, T, bits, V=None, F=None):
        """matter `held` carried for a time T along `flow` to the pose `body`, then one solve of weight density / g."""
        t0 = time.time()

        def source(X):
            q, _, off = travel.carried(X, held, ("speed",), flow, T, self.sub)
            return q["speed"], off
        self.source = source if T else (lambda X: (held.holds["speed"](X), ~held.where(X)))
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
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        fluid = S @ V - push
        total = fluid + ab * (MB @ V) - gb
        m, rb = sym(M), self.rho + self.extra
        diff = travel.Bits(V[:3] - bits.a, travel.hat(V[3:]) - bits.M)
        q = dict(V=V.tolist(), fluid=fluid.tolist(), total=total.tolist(), S=S.tolist(), loss=self.mu * sym(K), K=.5 * self.rho * m, Kwas=.5 * self.rho * sq,
                 lost=.5 * self.rho * (m + sq - 2 * float(r @ x)) + rb * diff.energy(body.vol, E), Kb=float(rb * travel.Bits.rigid(V).energy(body.vol, E)), Kbwas=float(rb * bits.energy(body.vol, E)),
                 mirror=.5 * self.rho * (4 * m - 4 * float(r @ x) + sq))
        q = {**self.info, **q, "t_setup": t1 - t0}
        return new, x, q

    def go(self, t, told=None, F=None):
        """one step of length t. told: time since the step's start -> (pose, six speeds); else free, under the load F."""
        e = self.e
        g1, g2 = (1 - e) * t / 2, e * t
        s0, x0 = self.space, self.x
        V0 = x0[-6:]
        was = self.fluid(s0, x0)
        bits = travel.Bits.rigid(V0)
        K0 = .5 * self.rho * self.last
        out = {}
        speed = lambda q: told(q)[1] if told else None
        if g1 > 0:
            sp_, xp = self.prev or (s0, x0)
            q1 = told(g1)[0] if told else moved(s0.body, 1.5 * V0 - .5 * xp[-6:], g1)
            way = travel.Told(s0.body, q1, g1)
            fa = self.blend([(1.5, s0, x0), (-.5, sp_, xp)], way)
            bits = bits.turned(q1.R @ s0.body.R.T)
            s1, x1, a = self.stage(q1, g1, was, fa, g1, bits, speed(g1), F)
            a["T"] = a["Kwas"] - K0
            out["first"] = a
            w1 = lambda Y: travel.carried(Y, was, ("speed",), fa, g1, self.sub)[0]["speed"]
            here = self.fluid(s1, x1)
            u1 = here.holds["speed"]
            held = travel.Material(here.where, dict(speed=lambda Y: 2 * u1(Y) - w1(Y)))
            bits = bits.mirror(x1[-6:])
            K1 = a["mirror"]
            parts = [(1.5, s1, x1), (-.5, s0, x0)]
            self.prev = (s1, x1)
        else:
            s1, x1, held, K1, parts = s0, x0, was, K0, [(1., s0, x0)]
        V1 = sum(f * x[-6:] for f, _, x in parts)
        q2 = told(t)[0] if told else moved(s1.body, V1, g1 + g2)
        way = travel.Told(s1.body, q2, g1 + g2)
        s2, x2, b = self.stage(q2, g2, held, self.blend(parts, way), g1 + g2, bits.turned(q2.R @ s1.body.R.T), speed(t), F)
        b["T"] = b["Kwas"] - K1
        out["last"] = b
        self.last = 2 * b["K"] / self.rho if self.rho else 0.0
        self.space, self.x, self.body = s2, x2, q2
        return out

    def rest(self, body, V):
        """the slow flow round a solid with speed V: a start."""
        rho, extra, self.rho, self.extra = self.rho, self.extra, 0.0, 0.0
        q = self.step(body, None, V=V)
        self.rho, self.extra, self.prev = rho, extra, None
        return q
