"""card 6's scene, added to scenes.json"""
import json, math, draw
a = .15 * math.pi; S = [draw.fin('N2', 100., 0, (2., 1., .05), [(0, 3 - a / 2), (1 / .15, a), (0, 1 - a / 2)])]
O = [s for s in json.load(open('scenes.json')) if s['name'] != 'N2'] + S; open('sc6.json', 'w').write('[' + ',\n'.join(json.dumps(s) for s in O) + ']'); print(json.dumps(S))
