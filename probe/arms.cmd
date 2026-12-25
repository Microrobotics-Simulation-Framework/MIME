a1	python press.py a1.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5
a2	python press.py a2.json sig=.1 Hs=1 dt0=.015 grow_t=1.1 tend=5
a4	python press.py a4.json sig=.1 Hs=1 dt0=.0075 grow_t=1.05 tend=3.5
a5	python press.py a5.json sig=.1 Hs=.5 dt0=.015 grow_t=1.1 tend=5
a6	python press.py a6.json sig=.1 Hs=3 dt0=.0075 grow_t=1.05 tend=3.5
b06	python press.py b06.json sig=.06 Hs=1 dt0=.01 grow_t=1.2 tend=5
b036	python press.py b036.json sig=.036 Hs=1 dt0=.004 grow_t=1.2 tend=4
b022	python press.py b022.json sig=.022 Hs=1.5 dt0=.0015 grow_t=1.2 tend=3.5
p1	python press.py p1.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 ox=.7 oy=.55
p2	python press.py p2.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 rot=.35
p3	python press.py p3.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 rot=.8 oy=.9
off	python press.py off.json sig=.1 Hs=1 dt0=.03 grow_t=1.1 tend=5 law=off
rel	python press.py rel.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=12 release=4
hit0	python press.py hit0.json sig=.1 Hs=2 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=0 tend=8
hit1	python press.py hit1.json sig=.1 Hs=2 dt0=.11 grow_t=1. mu=.0003 v0=.03 push=0 transport=1 tend=8
L	python sweep.py L.jsonl hold @grow=.2,Hb=.02,steps=20,K=6,bR=.05 sig=.01/.001/.0001
L2	python sweep.py L2.jsonl hold @grow=.2,Hb=.02,steps=20,K=6,bR=.05,ox=.81,oy=.57 sig=.01/.001/.0001
M	python sweep.py M.jsonl ref @grow=.2,Hb=.02,bR=.05,mode=path,tie=1e-3 sig=.01/.001/.0001
