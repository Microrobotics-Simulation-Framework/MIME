B1	python sweep.py B1.jsonl hold @grow=.2,Hb=.04,steps=60,K=5,bR=.1,g0=30,tieh=.001,kappa=.003 sig=.01/.001/.0003
B2	python sweep.py B2.jsonl hold @grow=.2,Hb=.04,steps=60,K=6,bR=.1,g0=30,tieh=.001,kappa=.003,ox=.81,oy=.57 sig=.01/.001/.0003
B3	python sweep.py B3.jsonl hold @grow=.2,Hb=.04,steps=60,K=7,bR=.05,g0=30,tieh=.001,kappa=.003,ox=.23,oy=.11 sig=.01/.001/.0003
B4	python sweep.py B4.jsonl hold @grow=.2,Hb=.02,steps=60,K=8,bR=.05,g0=30,tieh=.001,kappa=.003,ox=.23,oy=.11 sig=.01/.001/.0001
Mu	python sweep.py Mu.jsonl ref @grow=.2,Hb=.04,bR=.1,mode=path,tie=1e-3 sig=.01/.001/.0003
Mv	python sweep.py Mv.jsonl ref @grow=.2,Hb=.04,bR=.05,mode=path,tie=1e-3 sig=.01/.001/.0003
b06h	python press.py b06h.json sig=.06 Hs=1 dt0=.005 grow_t=1.1 tend=3
l06h	python lub.py l06h.json bR=.2 sig=.06 Hb=.02 dt0=.005 grow_t=1.1 tend=3
l06g	python lub.py l06g.json bR=.2 sig=.06 Hb=.02 dt0=.01 grow_t=1.2 tend=4
l036g	python lub.py l036g.json bR=.2 sig=.036 Hb=.02 dt0=.004 grow_t=1.2 tend=4
