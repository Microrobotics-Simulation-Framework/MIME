Lrel	python lub3.py Lrel.json bR=.2 sig=.1 Hs=5 tend=14 dt0=0.01 grow_t=1.2 kap=8 release=4
Lrelh	python lub3.py Lrelh.json bR=.05 sig=.1 Hs=5 Kmax=12 tend=14 dt0=0.01 grow_t=1.2 kap=8 release=4 rot=.384
Lslide	python lub3.py Lslide.json bR=.2 sig=.1 Hs=5 tend=5.5 dt0=0.01 grow_t=1.2 kap=8 side=.01 sidet=4 dtev=.05
Lr2	python lub3.py Lr2.json bR=.2 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8
Lr1	python lub3.py Lr1.json bR=.1 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=12
Lr05	python lub3.py Lr05.json bR=.05 sig=.01 Hs=1000 Hbmax=.03 g0d=.1 tend=40 dt0=1e-4 grow_t=1.3 kap=8 Kmax=13 rot=.384
