c2b	python one.py c2b.json bR=0.1427 sig=0.1495 g0d=0.625 p0r=7.19 nu=0.33 G=3.282 mu=1.154 tend=3.517 Hs=5 dt0=.01 grow_t=1.2 kap=4 Kmax=12 ox=0.986 oy=0.678 rot=0.8330
l2	python lub3.py l2.json bR=0.1427 sig=0.1495 g0d=0.625 p0r=7.19 nu=0.33 G=3.282 mu=1.154 tend=3.517 Hs=5 dt0=.01 grow_t=1.2
raa	python one.py raa.json bR=.01 sig=10 law=off Hs=1000 Hbmax=.5 kap=4 Kmax=12 release=1e-9 gopen=1e9 steps=5 pull=1 g0d=400 ox=.4 oy=.3 rot=0 dt0=3.464 grow_t=1.1 tend=1e9
