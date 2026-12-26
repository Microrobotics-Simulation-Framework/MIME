t0	python snap.py r p:t=.02,p:t=.04,p:t=.08 0.5,0.4 0,100,1000
t1	python snap.py r p:t=.15,p:t=.3,p:t=.066:g=.4 0.5,0.4 0,100,1000
g0	python snap.py r p:t=.066:g=.005,p:t=.066:g=.05,p:t=.066:g=.12 0.5,0.4 0,100,1000
o0	python snap.py r p:t=.066:one=1,p:t=.066:one=1:L=2.56,p:t=.02:one=1 0.5,0.4 0,100,1000
o1	python snap.py r p:t=.3:one=1,p:t=.3:one=1:L=2.56,p:t=.066:cy=2.6 0.5,0.4 0,100,1000
b0	python snap.py r b6,b6@.55 0.5,0.4 100,10000
b1	python snap.py r b2,b2@.55 0.5,0.4 0,100,1000
