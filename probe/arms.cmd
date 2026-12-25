q3a	python press.py q3a.json sig=.1 Hs=3 dt0=.0075 grow_t=1.05 tend=3 qw=10
q3b	python press.py q3b.json sig=.1 Hs=3 dt0=.0075 grow_t=1.05 tend=3 qw=100
q3c	python press.py q3c.json sig=.1 Hs=3 dt0=.03 grow_t=1.2 tend=5 qw=100
q3d	python press.py q3d.json sig=.1 Hs=3 dt0=.0075 grow_t=1.05 tend=3 qw=10000
q1a	python press.py q1a.json sig=.1 Hs=1 dt0=.0075 grow_t=1.05 tend=3 qw=100
h05	python press.py h05.json sig=.1 Hs=.5 dt0=.0075 grow_t=1.05 tend=2.5
l4	python lub.py l4.json bR=.2 sig=.1 Hb=.02 dt0=.0075 grow_t=1.05 tend=3.5
Ls	python sweep.py Ls.jsonl hold @grow=.2,Hb=.01,steps=8,K=6,bR=.05,start=1,tieh=.001,kappa=.01 sig=.01/.001/.0001
Lt	python sweep.py Lt.jsonl hold @grow=.2,Hb=.01,steps=8,K=6,bR=.05,start=1,tieh=.001,kappa=.01,ox=.81,oy=.57 sig=.01/.001/.0001
Lu	python sweep.py Lu.jsonl hold @grow=.2,Hb=.02,steps=30,K=6,bR=.05,tieh=.001,kappa=.01 sig=.01/.001
Ms	python sweep.py Ms.jsonl ref @grow=.2,Hb=.01,bR=.05,mode=path,tie=1e-3 sig=.01/.001/.0001
