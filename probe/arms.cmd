A1	python sweep.py A1.jsonl hold @grow=.2,Hb=.02,steps=90,K=6,bR=.05,g0=3,tieh=.001,kappa=.003 sig=.01/.001/.0001
A2	python sweep.py A2.jsonl hold @grow=.2,Hb=.02,steps=90,K=6,bR=.05,g0=3,tieh=.001,kappa=.003,ox=.81,oy=.57 sig=.01/.001/.0001
A3	python sweep.py A3.jsonl hold @grow=.2,Hb=.02,steps=90,K=6,bR=.05,g0=30,tieh=.001,kappa=.003,ox=.23,oy=.11 sig=.01/.001/.0001
Mt	python sweep.py Mt.jsonl ref @grow=.2,Hb=.02,bR=.05,mode=path,tie=1e-3 sig=.01/.001/.0001
