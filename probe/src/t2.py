import fe, time
t = time.time()
for q in (10,):
    for n in (8, 1):
        d = fe.Corner(q * 1.2597e-6, n)
        for var in ('plain', 'term'):
            d.comp(var); u, F, it, ok = d.rest(); o = d.out(u, F); print(q, n, var, it, ok, {k: float('%.5g' % o[k]) for k in ('load', 'approach', 'width', 'peak', 'xc', 'n_eff', 'nodes', 'ncp')}, round(time.time() - t, 1))
d = fe.Disc(10 * fe.F1, 8); u, F, it, ok = d.rest(); print(d.out(u, F)['peak'])
