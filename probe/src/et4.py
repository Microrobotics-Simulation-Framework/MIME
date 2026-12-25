"""et3 with repair 2: end's cell carries the cell's rows plus three difference rows in the pieces' own coordinates."""
import numpy as np
import et3
from et3 import VAR

E0 = dict(R1=2.5, R2=4.0, R1p=0.0, R2p=0.0)
VAR['Xw'] = dict(funcs='split', rows='part', lift='hw', tipcut='diff', band='all', enr=E0)
VAR['Xk'] = dict(funcs='split', rows='part', lift='hw', tipcut='diff', band='all', enr=E0, keep=True)
VAR['Xw0'] = dict(funcs='split', rows='part', lift='hw', tipcut='diff', enr=E0)
VAR['Hw'] = dict(funcs='split', rows='part', lift='hw', tipcut='diff', band='all')
VAR['Hs'] = dict(funcs='split', rows='part', lift='hw', band='side')
VAR['Hcs'] = dict(funcs='split', rows='cell', lift='hw', band='side')
VAR['Xcs'] = dict(funcs='split', rows='cell', lift='hw', band='side', enr=E0)


class Rig(et3.Rig):
    def __init__(s, *a, **k):
        s.diff = k.get('tipcut') == 'diff'
        if s.diff:
            k['tipcut'] = 'share'
        s.sideonly = k.get('band') == 'side'
        if s.sideonly:
            k['band'] = 'all'
        s.dw = {}
        k.pop('keep', None)
        s.closed = k.pop('closed', False)
        super().__init__(*a, **k)

    def _geom(s):
        if s.closed:            # opening shut: the side functions stay, there is no piece under the end to cut off
            s.alltips = []
        super()._geom()

    def _number(s):
        if s.sideonly:
            s.pseg = []
        super()._number()
        if not s.diff:
            return
        first = {}
        for p in s.pbox:
            ij = s.rects[s.parts[p][0]][:2]
            first.setdefault(ij, min(e[0] for q in s.pbox if s.rects[s.parts[q][0]][:2] == ij for e in s.prow[q]))
        for p in list(s.pbox):
            g = s.parts[p]
            ij = s.rects[g[0]][:2]
            r0 = first[ij]
            al, x0, x1 = s.alpha[ij]
            yt = s.tipcells[ij]
            top = s.yl[ij[1] + 1]
            if all(s.rects[r][5] <= yt for r in g):
                s.prow[p] = [(r0, -1, 0.0)]
                s.dw[p] = (0.0, None)
            elif s.rects[g[0]][3] <= x0:
                s.prow[p] = [(r0, -1, 0.0), (r0 + 3, -1, 0.0)]
                s.dw[p] = (1 - al, (s.xl[ij[0]], x0, yt, top))
            else:
                s.prow[p] = [(r0, -1, 0.0), (r0 + 3, -1, 0.0)]
                s.dw[p] = (-al, (x1, s.xl[ij[0] + 1], yt, top))

    def psis(s, r, x, y):
        p = s.part_of[r]
        if p not in s.dw:
            return super().psis(r, x, y)
        r0 = s.prow[p][0][0]
        wg, box = s.dw[p]
        out = []
        for row, w, bx in ((r0, 1.0, s.pbox[p]), (r0 + 3, wg, box)):
            if bx is None:
                continue
            a, b, c, d = bx
            z, o = np.zeros_like(x), np.ones_like(x)
            out += [(row, w * o, z, z), (row + 1, w * ((x - .5 * (a + b)) / (b - a)), w * o / (b - a), z),
                    (row + 2, w * ((y - .5 * (c + d)) / (d - c)), z, w * o / (d - c))]
        return out
