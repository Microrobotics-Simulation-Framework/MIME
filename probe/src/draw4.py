"""card 4's scenes, added to scenes.json"""
import json, math, draw
from scipy.optimize import brentq
R = round(brentq(lambda r: 2 * (r - .05) * math.sin(math.pi - 2 / r) - .05, .6368, .66), 5); a = .35 * math.pi
S = [draw.fin('R5', 100., 0, (2., 1., .05), [(1 / R, 4.)], plain=R), draw.fin('N1', 100., 0, (2., 1., .05), [(0, 3 - a / 2), (1 / .35, a), (0, 1 - a / 2)])]
O = json.load(open('scenes.json')); O = [s for s in O if s['name'] not in ('R5', 'N1')] + S; open('sc4.json', 'w').write('[' + ',\n'.join(json.dumps(s) for s in O) + ']'); print(json.dumps(S))
