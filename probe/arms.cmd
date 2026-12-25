p2	python press.py p2.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 rot=.35
p3	python press.py p3.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 rot=.8 oy=.9
rel	python press.py rel.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=12 release=4
hit0	python press.py hit0.json sig=.1 Hs=2 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=0 tend=8
hit1	python press.py hit1.json sig=.1 Hs=2 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=1 tend=8
