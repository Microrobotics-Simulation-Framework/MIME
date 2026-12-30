"""One step of the frozen time rule of seats/r7crr/FROZEN.md (11:00 UTC, 28 Dec), e = 1/4: carry (1-e)/2 of the step, solve, mirror, carry the
rest, solve with the weight of the share e. Two weights and poses, the same symmetric matrix form. Other e only as controls: e = 1: one solve.
e = 0: the two-step backward rule: one solve against 4/3 of the last flow - 1/3 of the one before, each carried from its own time
(the older one through both ways back); its first step is one with e = 1/16."""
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


def like(b, o):
    """solid b at its place, but with the carried lattice of o (a march may change its lattice between two steps)."""
    if not hasattr(o, "skew") or np.array_equal(b.skew, o.skew):
        return b
    return o.at(b.c, b.S @ o.skew)


class March(Base):
    def __init__(self, *a, e=.25, follow="pull", order=4, **k):
        super().__init__(*a, carry="way", **k)
        self.order = order
        self.e, self.follow, self.old = float(e), follow, None      # old: state before the last step, and the last step's way back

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
                        u[f] += a * S.pulled(X[f], x, Y, like(body, S.body), V)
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
        """one step of length t. told: time since the step's start -> (pose, six speeds); else free, under the load F (six numbers, or a function of the time since the step's start)."""
        push = lambda u: F(u) if callable(F) else F
        s0, x0, y0 = self.space, self.x, self.y
        b0 = like(s0.body, told(0.)[0]) if told else s0.body      # the solid at the start, on the lattice of the new places
        V0, now = x0[-6:], self.fluid(s0, x0)
        bits = travel.Bits.rigid(V0)
        K0 = .5 * self.rho * self.last
        speed = lambda q: told(q)[1] if told else None
        back = lambda flow, T: (lambda X: travel.back(X, flow, T, self.sub, self.order))
        if self.e == 0 and self.old:                    # two steps back
            sp_, xp, yp, mat, foot, turn, Kp = self.old
            Va = 1.5 * V0 - .5 * xp[-6:]
            q2 = told(t)[0] if told else moved(s0.body, Va, t)
            way = back(self.blend([(1.5, s0, x0, y0), (-.5, sp_, xp, yp)], travel.Told(s0.body, q2, t)), t)
            Q = q2.R @ s0.body.R.T
            both = bits.turned(Q).mix(4 / 3, travel.Bits.rigid(xp[-6:]).turned(Q @ turn), -1 / 3)
            s2, x2, y2, b = self.stage(q2, t / 1.5, [(4 / 3, now, way), (-1 / 3, mat, lambda X: foot(way(X)))], both, speed(t), push(t))
            b["T"] = [b["Kcarried"][0] - K0, b["Kcarried"][1] - Kp]
            out = dict(last=b)
        else:
            e = self.e or 1 / 16
            g1, g2 = (1 - e) * t / 2, e * t
            out = {}
            if g1 > 0:
                q1 = told(g1)[0] if told else moved(s0.body, V0, g1)
                wa = back(self.blend([(1., s0, x0, y0)], travel.Told(b0, q1, g1)), g1)
                bits = bits.turned(q1.R @ b0.R.T)
                s1, x1, y1, a = self.stage(q1, g1, [(1., now, wa)], bits, speed(g1), push(g1))
                a["T"] = [a["Kcarried"][0] - K0]
                out["first"] = a
                here = self.fluid(s1, x1)
                held = travel.Material(here.where, dict(speed=lambda Y: 2 * here.holds["speed"](Y) - now.holds["speed"](wa(Y))))
                bits = bits.mirror(x1[-6:])
                K1 = a["mirror"]
                parts = [(2., s1, x1, y1), (-1., s0, x0, y0)]
            else:
                s1, x1, held, K1, parts, wa = s0, x0, now, K0, [(1., s0, x0, y0)], None
            q2 = told(t)[0] if told else moved(s1.body, sum(f * x[-6:] for f, _, x, _ in parts), g1 + g2)
            way = back(self.blend(parts, travel.Told(s1.body, q2, g1 + g2)), g1 + g2)
            s2, x2, y2, b = self.stage(q2, g2, [(1., held, way)], bits.turned(q2.R @ s1.body.R.T), speed(t), push(t))
            b["T"] = [b["Kcarried"][0] - K1]
            out["last"] = b
            if wa:
                way = (lambda f, g: lambda X: f(g(X)))(wa, way)
        self.old = (s0, x0, y0, now, way, q2.R @ s0.body.R.T, K0)
        self.last, self.lost = 2 * b["K"] / self.rho if self.rho else 0.0, b["loss"]
        self.al = self.rho / (t / 1.5 if self.e == 0 and len(out) == 1 and "first" not in out else (self.e or 1 / 16) * t)
        self.space, self.x, self.y, self.body = s2, x2, y2, q2
        return out

    def rest(self, body, V):
        """the slow flow round a solid with speed V: a start."""
        rho, extra, self.rho, self.extra = self.rho, self.extra, 0.0, 0.0
        q = self.step(body, None, V=V)
        self.rho, self.extra, self.old = rho, extra, None
        return q
