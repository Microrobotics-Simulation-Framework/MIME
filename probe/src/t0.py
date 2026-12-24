import st, json, sys
for g, off, pad, c, a in ((.01,-.003,1,'wet ask','W'),(.01,-.003,1,'hol','P'),(.1,.3,1,'hol','W'),(.1,.3,1,'wet ask','W'),(.1,.3,1,'','W')):
    r = st.run(st.J('t', 'cyl', g, (.21, off, 0.), pad=pad, cells=c, arm=a)); print(g, off, pad, c, a, *[r.get(k) for k in ('err','slide','unknowns','rows','leaves','freed','iters','stop_reached','least_pivot','vol','energy','wall','error','tb')], flush=True)
for q in range(4):
    r = st.run(st.J('t', 'cyl', .01, st.aligned(q, -.003, .21), pad=0)); print(q, r.get('err'), r.get('unknowns'), r.get('error'), flush=True)
r = st.run(dict(st.eigs()[3], pad=0)); print(r.get('eig'), r.get('error'), r.get('tb'), r['wall'])
