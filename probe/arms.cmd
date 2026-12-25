z	python sweep.py z.jsonl ref @grow=.2 mode=hard,bR=.1/.05/.025,Hb=.02 mode=hard,bR=.1/.05/.025,Hb=.01
m	python sweep.py m.jsonl ref @grow=.2 bR=.1/.05/.025,sig=.1/.03/.01/.003/.001,Hb=.01 bR=.05,sig=.01/.001,Hb=.005/.02
n	python sweep.py n.jsonl ref @grow=.2,g0=10,Hb=.02 bR=.05,sig=.01,p0r=100/10/1/.1/.01/.001/.0001 bR=.05,sig=.001,p0r=100/10/1/.1/.01/.001
la	python sweep.py la.jsonl hold @grow=.3,Hb=.04,steps=25 bR=.1,sig=.01,K=1/2/3/4/5/6
lb	python sweep.py lb.jsonl hold @grow=.3,Hb=.04,steps=25 bR=.1,sig=.01,K=2/4/6,g0=30
lc	python sweep.py lc.jsonl hold @grow=.3,Hb=.04,steps=60 bR=.1,sig=.01,K=1/2/3/4/5/6,mode=off
ld	python sweep.py ld.jsonl hold @grow=.3,Hb=.015,steps=25 bR=.1,sig=.001,K=3/5/7
lm	python sweep.py lm.jsonl ref @grow=.3 bR=.1,sig=.01,Hb=.04/.02 bR=.1,sig=.001,Hb=.015/.0075 bR=.1,Hb=.04/.02/.015/.0075,mode=hard
