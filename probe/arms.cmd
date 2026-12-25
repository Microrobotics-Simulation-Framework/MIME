flag	python flag.py flag.json
d1	python sweep.py d1.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2,mode=dual bR=.05,sig=.01,p0r=100/10/1/.1/.01
d2	python sweep.py d2.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2,mode=dual bR=.05,sig=.001,p0r=100/10/1/.1/.01
t0	python press.py t0.json sig=.1 Hs=4 dt0=.03 grow_t=1.2 tend=3
t0off	python press.py t0off.json sig=.1 Hs=4 dt0=.03 grow_t=1.2 tend=12 law=off
t0k	python press.py t0k.json sig=.1 Hs=4 dt0=.03 grow_t=1.2 tend=12 K_film=2
t3	python press.py t3.json sig=.03 Hs=3 g0d=.3 dt0=.01 grow_t=1.2 tend=3
