"""scene of scenes.json for the form's programs; sc.get replaced by it"""
import json, os, math, numpy as np, scene3 as sc
ALL = {s['name']: s for s in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'scenes.json')))}
_g = sc.get
def get(name, general=False):
    if name not in ALL: return _g(name)
    s = ALL[name]; b = dict(name='sheet', kind='bent', ratio=s['ratio'], c=s['c'], half=s['half'], arcs=s['arcs'], beta=s['beta'])
    if s['plain']: b['Rad'] = s['plain']
    if s['ang']:
        a = np.array(s['axis']) / np.linalg.norm(s['axis']); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); b['Q'] = (np.eye(3) + math.sin(s['ang']) * K + (1 - math.cos(s['ang'])) * K @ K).tolist()
    return dict(sc.fin(name, [b], sc.sheet_loads(b), s['al']), mirror=s['mirror'], gaps=s['gaps'])
sc.get = get
