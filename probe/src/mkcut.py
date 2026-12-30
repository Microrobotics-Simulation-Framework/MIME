"""mkcut.py: control scenes made from known ones: a box cut in two welded pieces"""
import json, copy, gen3s
L = lambda n: json.load(open('scenes3/%s.json' % n))
gen3s.save(gen3s.cut('cut-tilt3', L('tilt3'), 'rigid', 1e6)); gen3s.save(gen3s.cut('cut-tilt3-dense', L('tilt3-dense'), 'rigid', 1e6))
d = L('block-100-0.35-0'); gen3s.save(gen3s.cut('cut-block', d, 100., 100.))
w = copy.deepcopy(L('cut-block')); b = d['bodies'][0]; w['bodies'] = [b]; w['name'] = 'one-block'; w.pop('welds')           # the same loads on the uncut body
for l in w['loads']: l['parts'] = [dict(l['parts'][0], on=b['name'])]
gen3s.save(w)
