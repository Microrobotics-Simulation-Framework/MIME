m1	python sweep.py m1.jsonl ref @grow=.3,Hmax=.12,half=1.3,bR=.2,R=6,mode=path,tie=1e-3 sig=.1,Hb=.005 sig=.06,Hb=.006 sig=.036,Hb=.0036 sig=.022,Hb=.0033 sig=.0001,Hb=.0036
c1	python press.py c1.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=30 K_film=2 law=off
c2	python press.py c2.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=30 K_film=2
c3	python press.py c3.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=30 K_film=3 law=off
c4	python press.py c4.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=30 K_film=4 law=off
n45	python press.py n45.json sig=.1 Hs=1 dt0=.03 grow_t=1.2 tend=5 nu=.45
