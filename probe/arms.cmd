hp	python run.py out.json hp q=0.1,1,10,100
hp01	python run.py out.json hp q=1,10 sfac=0.1
hp10	python run.py out.json hp q=10,100 sfac=10
c01	python run.py out.json cells q=0.1 n=40,20,8,4,2,1,0.5,0.2 off=0,0.125,0.25,0.5
c1	python run.py out.json cells q=1 n=40,20,8,4,2,1,0.5,0.2 off=0,0.125,0.25,0.5
c10	python run.py out.json cells q=10 n=40,20,8,4,2,1,0.5,0.2 off=0,0.125,0.25,0.5
c100	python run.py out.json cells q=100 n=80,40,20,8,4,2,1,0.5,0.2 off=0,0.125,0.25,0.5
cs01	python run.py out.json cells sfac=0.1 q=1,10 n=40,8,4,2,1,0.5 off=0,0.25,0.5
cs10	python run.py out.json cells sfac=10 q=10,100 n=40,8,4,2,1,0.5 off=0,0.25,0.5
dbl	python run.py out.json cells q=10,100 n=20,8,2 off=0,0.25 var=all
fz1	python run.py out.json frozen q=1 n=20,8,4,2,1,0.5 off=0,0.25,0.5
fz10	python run.py out.json frozen q=10 n=20,8,4,2,1,0.5 off=0,0.25,0.5
fz100	python run.py out.json frozen q=100 n=20,8,4,2,1,0.5 off=0,0.25,0.5
dy8	python run.py out.json dyn q=100 n=8 var=plain dt=1,1e-3,1e-4 g0=4,100,1000 cap=0,2,-1
dy1	python run.py out.json dyn q=100 n=1 var=plain,term dt=1,1e-3,1e-4 g0=4,100,1000 cap=0,2
dy1q	python run.py out.json dyn q=1 n=8 var=plain dt=1,1e-3,1e-4 g0=4,100 cap=0
