d10	python run.py out.json half prof=disc q=10 n=40,20,8,4,2,1,0.5 off=0,0.125,0.25,0.5
d100	python run.py out.json half prof=disc q=100 n=40,20,8,4,2,1,0.5 off=0,0.125,0.25,0.5
t3_10	python run.py out.json half prof=two a=3 q=10 n=40,8,4,2,1,0.5 off=0,0.125,0.25,0.5
t6_10	python run.py out.json half prof=two a=6 q=10 n=40,8,4,2,1,0.5 off=0,0.125,0.25,0.5
t3_100	python run.py out.json half prof=two a=3 q=100 n=40,8,4,2,1 off=0,0.125,0.25,0.5
t6_100	python run.py out.json half prof=two a=6 q=30 n=40,8,4,2,1,0.5 off=0,0.125,0.25,0.5
sk10	python run.py out.json half prof=skew kap=0.5 q=10 n=40,8,4,2,1,0.5 off=0,0.125,0.25,0.5
sk100	python run.py out.json half prof=skew kap=0.5 q=100 n=40,8,4,2,1,0.5 off=0,0.125,0.25,0.5
