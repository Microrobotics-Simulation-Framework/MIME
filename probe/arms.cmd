r1	python one.py r1.json bR=.1 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=12
r05	python one.py r05.json bR=.05 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=13 rot=.384
Lr1	python lub3.py Lr1.json bR=.1 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=12
Lr05	python lub3.py Lr05.json bR=.05 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=13 rot=.384
