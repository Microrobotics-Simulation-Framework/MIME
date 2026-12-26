"""small moves. t3.py nq dx dy mu gap [rows shared]: power of four loads as the sheet moves one cell; the worst bends followed down"""
import sys
from soft import *
import ref
nq, dx, dy, mu, g = int(sys.argv[1]), *map(float, sys.argv[2:6]); Loop.half = True; memo = {}
def P(s):
    if s not in memo: x, y = 2.1+dx*s, g+dy*s; F = Form([sheet(x, y, 3., .2, mu, .5)], 1., nq=nq, kq=.7 if nq > 8 else .7); memo[s] = np.diag(F.solve(ref.loads((x+1.5, y+.1), 1.5))); print('%.7f' % s, memo[s], F.unk, F.dropped, flush=True)
    return memo[s]
S = np.linspace(0, 1, 27); V = np.array([P(s) for s in S]); b = np.abs(V[2:]-2*V[1:-1]+V[:-2])/V[1:-1]
for ld in (0, 1):
    i = int(np.argmax(b[:, ld]))+1; lo, hi = S[i-1], S[i+1]
    while hi-lo > 3e-6: m = (lo+hi)/2; lo, hi = (lo, m) if abs(P(m)[ld]-P(lo)[ld]) > abs(P(hi)[ld]-P(m)[ld]) else (m, hi)
    print('LOAD', ld, 'at', lo, 'move', hi-lo, 'relative change', (P(hi)/P(lo)-1), 'over the cell', V.max(0)/V.min(0)-1, flush=True)
