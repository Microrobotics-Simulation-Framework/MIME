"""lay.py DENSITY WHICH SCENE...: one step, no flow before it, against fitted triangles whose size follows the layer; control: the same file with its ramps stopped at the third half length"""
import sys, json, time, types, numpy as np, own, mref, form
t = open('form.py').read(); a = "max(0, math.ceil(math.log2(w*h/2**cap/(lay*rho0**-.5))) if rho0 else 0)"; assert t.count(a) == 1; open('form_three.py', 'w').write(t.replace(a, '0')); import form_three as old
ar = float(sys.argv[1]); out = open('out.txt', 'a')
for nm in sys.argv[3:]:
    sc, B, _ = own.scene('%s@%g' % (nm, ar)); L = sc['loads']; R = [mref.Ref(sc, q) for q in (.8, .5)]; f0 = lambda j, x, g: mref.force(L[j], x)*((g == L[j]['body']) if L[j]['body'] >= 0 else (g < 0))[:, None]
    print(json.dumps(dict(scene=nm, density=ar, arm='reference, coarse against fine', err=own.pct(R[0].Pm, R[1].Pm))), file=out, flush=True)
    for arm, F, kw in [(('frozen', form.Form, {}), ('three ramps only', old.Form, {}), ('frozen, half cells', form.Form, dict(h=.5)))[int(sys.argv[2])]]:
        t0 = time.time(); s = F([dict(b, rho=ar) for b in B], (6., 4.5), ar, **kw).solve(len(L), f0); print(json.dumps(dict(scene=nm, density=ar, arm=arm, err=own.pct(s.P, R[1].Pm), n=s.n, pts=s.npt, ramps=len(s.ws), sec=round(time.time()-t0))), file=out, flush=True)
