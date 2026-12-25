a1	python press.py a1.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5
a4	python press.py a4.json sig=.1 Hs=1 dt0=.0075 grow_t=1.05 tend=2.2
p3	python press.py p3.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 rot=.8 oy=.9
hold	python sweep.py hold.jsonl hold @grow=.2,Hb=.04,steps=60,K=7,bR=.05,g0=30,tieh=.001,kappa=.003,ox=.23,oy=.11 sig=.01
