"""sobrun.py SCENE OUT key=value: R9SOB's frozen program on a judge's release scene (its own run(), only size, place and start given)"""
import sys, json, numpy as np, sob
d = json.load(open('sc/%s.json' % sys.argv[1])); O = sob.Soft; sob.Soft = lambda **k: O(box=(2*d['h'][0], 2*d['h'][1]), **k); sob.C0 = np.array(d['c']); sob.CASE['fresh'] = dict(G=d['G'], th=d['th'], F0=np.array(d['F0']), T=1., rho=d['rho'])
kv = dict(z.split('=') for z in sys.argv[3:]); sob.run('fresh', sys.argv[2], **{a: b if a == 'store' else float(b) for a, b in kv.items()})
