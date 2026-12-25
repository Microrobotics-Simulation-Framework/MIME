k1	python run.py out.json corner q=1 n=40,20,8,4,2,1,0.5
k10	python run.py out.json corner q=10 n=40,20,8,4,2,1,0.5
k100	python run.py out.json corner q=100 n=40,20,8,4,2,1,0.5
k100s	python run.py out.json corner q=100 sfac=0.1 n=40,8,2,1,0.5
dy1	python run.py out.json dyn q=100 n=1 var=plain,term dt=1,1e-3,1e-4 g0=4,100,1000 cap=0,2
dy8	python run.py out.json dyn q=100 n=8 var=term dt=1,1e-3,1e-4 g0=4,100,1000 cap=0
all	python run.py out.json cells q=10,100 n=1,0.5 off=0,0.125,0.25,0.5 var=all
