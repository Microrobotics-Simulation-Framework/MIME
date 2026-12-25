"""curves of the rig (cases25.Curve) as segment lists of bie.py"""
import numpy as np
def curve(c):
    o = []
    for s in c.segs:
        if s[0] == 'l': o.append(('l', tuple(c.world(s[1])), tuple(c.world(s[2]))))
        elif s[0] == 'a': o.append(('a', tuple(c.world(s[1])), s[2], s[3] + c.th, s[4] + c.th))
        else: raise ValueError('ellipse')
    return o
def rev(S): return [('l', s[2], s[1]) if s[0] == 'l' else ('a', s[1], s[2], s[4], s[3]) for s in S[::-1]]
def scene(case):
    B = [curve(b['curves'][0]) for b in case['bodies']]; W = rev(curve(case['box']['curves'][0])); return B + [W], [tuple(b['c']) for b in case['bodies']]
