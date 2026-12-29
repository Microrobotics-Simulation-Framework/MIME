"""Whatever a moving material stores travels with it: one routine for any declared stored quantity.

A material declares  where(Y)   which of these places it held when the step began, and
                    holds      {name: function of the place then -> amount per volume}, continued a little past its own edge.
carried(X, material, ...) takes points that this material holds NOW, asks for each which place its matter came from, and reads there
what the material declares. No material is named or treated apart; a name it does not declare is refused loudly.
The way back: dX/dtau = u(X, tau), from tau = dt to 0, with the flow the caller gives. If that flow keeps volume and moves the edges
as they really move, the way back takes the new room of a material exactly onto its old one: amounts are kept. What coarse
sub-steps leave of this is reported: `astray` marks points whose matter seems to come from another material's place."""
import numpy as np


def back(X, flow, dt, sub=1, order=4):
    """places the matter at X came from. flow(X, tau): speed, tau after the step's start. order: 1, 2 or 4 looks a piece."""
    if not sub:
        return X
    g = dt / sub
    for k in range(sub):
        t = dt - k * g
        a = flow(X, t)
        if order == 1:
            X = X - g * a
        elif order == 2:
            X = X - g * flow(X - g / 2 * a, t - g / 2)
        else:
            b = flow(X - g / 2 * a, t - g / 2)
            c = flow(X - g / 2 * b, t - g / 2)
            d = flow(X - g * c, t - g)
            X = X - g / 6 * (a + 2 * b + 2 * c + d)
    return X


def carried(X, material, names, flow, dt, sub=1, order=4):
    """{name: amount per volume now at X}, the places it came from, which of them were not the material's own."""
    Y = back(X, flow, dt, sub, order)
    return {n: np.asarray(material.holds[n](Y)) for n in names}, Y, ~material.where(Y)


class Material:
    def __init__(self, where, holds):
        self.where, self.holds = where, holds


# ---------------------------------------------------------------- the way of a solid during a step
def hat(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def spin(w):
    """rotation by the vector w."""
    a = np.sqrt(w @ w)
    if a < 1e-300:
        return np.eye(3)
    Q = hat(w / a)
    return np.eye(3) + np.sin(a) * Q + (1 - np.cos(a)) * Q @ Q


def log(R):
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    s, c = np.sqrt(w @ w), (np.trace(R) - 1) / 2
    return w if s < 1e-12 else w * np.arctan2(s, c) / s


class Told:
    """from one told pose to the next at even speed and even turning."""

    def __init__(self, a, b, dt):
        self.a, self.dt = a, dt
        self.V, self.w = (b.c - a.c) / dt, log(b.R @ a.R.T) / dt

    def at(self, t):
        return self.a.at(self.a.c + t * self.V, spin(t * self.w) @ self.a.R), np.concatenate([self.V, self.w])


class Bits:
    """the speed every bit of a solid holds: a + M r, r from its centre. Carried: each bit keeps its speed (room axes) while r turns."""

    def __init__(self, a, M):
        self.a, self.M = np.array(a, float), np.array(M, float)

    @classmethod
    def rigid(cls, V):
        return cls(V[:3], hat(V[3:]))

    def turned(self, R):
        return Bits(self.a, self.M @ R.T)

    def mirror(self, V):
        """2 x the solved rigid motion - these."""
        return Bits(2 * V[:3] - self.a, 2 * hat(V[3:]) - self.M)

    def momentum(self, vol, E):
        """per density: of the whole, and of turning about the centre. E: integral of r r^T there now."""
        L = self.M @ E - E @ self.M.T
        return np.concatenate([vol * self.a, [L[2, 1], L[0, 2], L[1, 0]]])

    def energy(self, vol, E):
        return .5 * (vol * self.a @ self.a + np.trace(self.M @ E @ self.M.T))

    def mix(self, a, other, b):
        return Bits(a * self.a + b * other.a, a * self.M + b * other.M)
