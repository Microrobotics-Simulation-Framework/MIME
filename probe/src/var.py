"""named one-change variants of the plane flow code"""
import numpy as np, presentx as px, prx
def setv(name, sc=None, win=None):
    prx.GD = 0.; prx.MD = 0.; prx.LP = 0; prx.TIE = 1; prx.SMOOTH = 0; prx.OWN = 1; prx.ELL = 0; prx.ROWS = 'all'; prx.IMP = 15 if name == 'imp' else 1; px.NG = 9; px.WIN = None; prx.RAMP = 1.25; prx.BETA = .7
    if name in ('base', 'co'): pass
    elif name == 'imp': pass
    elif name == 'smooth': prx.SMOOTH = 1
    elif name == 'untied': prx.TIE = 0
    elif name == 'imp0': prx.IMP = 0
    elif name == 'tree': px.WIN = win
    elif name == 'ng': px.NG = 13
    elif name in ('none', 'mean', 'big'): prx.ROWS = name
    elif name.startswith('cut'): prx.ROWS = float(name[3:])
    elif name == 'noown': prx.OWN = 0
    elif name == 'ell': prx.ELL = .5
    elif name == 'lp': prx.LP = 1
    elif name == 'treelp': prx.LP = 1; px.WIN = win
    elif name.startswith('md'): prx.MD = float(name[2:])
    elif name.startswith('gd'): prx.GD = float(name[2:])
    elif name == 'treenone': px.WIN = win; prx.ROWS = 'none'
    elif name == 'treeell': px.WIN = win; prx.ELL = .5
    elif name == 'treenoneell': px.WIN = win; prx.ROWS = 'none'; prx.ELL = .5
    elif name == 'treegd': px.WIN = win; prx.GD = 1.
    else: raise ValueError(name)
def scene(seed, name):
    import gen
    import os; s = next(s for s in gen.scenes(seed, True) if s['name'] == name); b = {k: v for k, v in s.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; b['rho'] = s['rho'] = s['rho']*float(os.environ.get('DENS', 1)); b.update(name='', group='', travel=0., probe=[]); return s, b
