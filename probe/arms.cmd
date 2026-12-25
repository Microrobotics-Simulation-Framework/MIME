flag	python flag.py flag.json
z	python sweep.py z.jsonl ref @grow=.12,Hb=.01,tie=1e-3,Hmax=.08 bR=.1/.05/.025,sig=.01/.001/.0001/.00001
n1	python sweep.py n1.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2 bR=.05,sig=.01,p0r=100/10/1/.1/.03/.01/.003
n2	python sweep.py n2.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2 bR=.05,sig=.001,p0r=100/10/1/.1/.03/.01/.003
hb	python sweep.py hb.jsonl hold @grow=.3,Hb=.04,steps=12 bR=.05,sig=.01,K=2/3/4/5
hc	python sweep.py hc.jsonl hold @grow=.3,Hb=.02,steps=12 bR=.05,sig=.001,K=3/4/5/6
hd	python sweep.py hd.jsonl hold @grow=.3,Hb=.04,steps=12,ox=.81,oy=.57 bR=.05,sig=.01,K=3/4/5 mode=off,bR=.05,sig=.01,K=2/3/4/5,steps=30
he	python sweep.py he.jsonl hold @grow=.3,Hb=.02,steps=12 bR=.1,sig=.01,K=3/4/5
p1	python press.py p1.json sig=.1 Hs=2 dt0=.03 grow_t=1.1 tend=4 budget=3000
p1off	python press.py p1off.json sig=.1 Hs=2 dt0=.03 grow_t=1.1 tend=4 law=off budget=3000
p1k	python press.py p1k.json sig=.1 Hs=2 dt0=.03 grow_t=1.1 tend=4 K_film=2 budget=3000
p3	python press.py p3.json sig=.03 Hs=2 dt0=.03 grow_t=1.1 tend=4 budget=3000
l1	python lub.py l1.json bR=.2 sig=.1 Hb=.02 dt0=.03 grow_t=1.1 tend=4
l3	python lub.py l3.json bR=.2 sig=.03 Hb=.01 dt0=.03 grow_t=1.1 tend=4
