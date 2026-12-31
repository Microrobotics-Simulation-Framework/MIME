import json, glob, re, numpy as np, sc, multi as m
for f, H in (('../runner_out/r10jmp-1/r10jmp-1-c5/files/out/c-C2-H0.5-sx0-sy0-t0.3-T.9-band5.json', '.5'), ('../runner_out/r10jmp-1/r10jmp-1-c25/files/out/c-C2-H0.25-sx0-sy0-t0.4-T.8-band5.json', '.25')):
    d = sc.load('C2'); s, p, r, _ = sc.form(d, dict(H=H)); b = s.B[1]; W = json.load(open(f)); J = [(w['t'], j, 100 * np.hypot(*np.reshape(j[4], (-1, 3)).T[:2]) / [162, 40]) for w in W for j in w['J'] if abs(np.log(max(j[6], 1e-300))) > .01]; J += [(w['t'], [l[0], l[1], l[2], 'later'], 100 * np.hypot(*np.reshape(l[3], (-1, 3)).T[:2]) / [162, 40]) for w in W for l in w['later']]
    print('H', H, 'box half', b.box, 'layer', b.L)
    for t, j, z in sorted(J, key=lambda v: -v[2].max())[:12]:
        if j[1][0] != 'b1': print(t, j[1], z); continue
        a, c = j[1][1:]; q = p(t); ca, sa = np.cos(q[1, 2]), np.sin(q[1, 2]); e = q[0, :2] - q[1, :2]; print('t %.2f' % t, j[1], 'x %.3f..%.3f y %.3f..%.3f' % (b.P.lo[a], b.P.hi[a], b.T.lo[c], b.T.hi[c]), 'mass/cut %.2f' % j[2], '%', np.round(z, 3), j[3] if j[3] == 'later' else '', 'disc centre in the box frame', np.round([ca * e[0] + sa * e[1], -sa * e[0] + ca * e[1]], 3))
