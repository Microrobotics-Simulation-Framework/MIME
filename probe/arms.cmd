q1	python sweep.py q1.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2,mode=path bR=.05,sig=.01,p0r=100/10/1/.1/.01/.001
q2	python sweep.py q2.jsonl ref @grow=.2,g0=10,Hb=.02,tie=1e-2,mode=path bR=.05,sig=.001,p0r=100/10/1/.1/.01/.001
q3	python sweep.py q3.jsonl ref @grow=.12,g0=10,Hb=.01,tie=1e-2,mode=path,Hmax=.08 bR=.1/.05/.025,sig=.01/.001/.0001/.00001
