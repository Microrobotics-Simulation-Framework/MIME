v1	python sweep.py v1.jsonl ref @grow=.2,Hb=.02,tie=1e-2,mode=path bR=.07,sig=.003/.0003,p0r=30/3/.3/.03/.003,g0=3/100
v2	python sweep.py v2.jsonl ref @grow=.2,Hb=.01,tie=1e-2,mode=path,nu=.45 bR=.15/.03,sig=.02/.0005,p0r=30/.3/.003,g0=30
v3	python sweep.py v3.jsonl ref @grow=.12,g0=10,Hb=.01,tie=1e-3,mode=path,Hmax=.08 bR=.1/.05/.025,sig=.01/.001/.0001
v4	python sweep.py v4.jsonl ref @grow=.12,g0=10,Hb=.005,tie=1e-3,mode=path,Hmax=.08 bR=.1/.05/.025,sig=.01/.001
