z-fd	python run.py fd seed=50 count=1 name=fd
z-ev	python run.py ev seed=50 count=1 name=ev
z-evr	python run.py ev seed=50 count=1 r=2 faces=0,bw name=evr
z-mev	python run.py mev N=20 dt=0.02 lo=0.0 hi=0.2 name=mev
z-mot	python run.py mot N=5 ck=2 names=X,Y,a,mu,FX name=mot
z-sc	python run.py scan N=20 dt=0.02 lo=0.0 hi=0.5 M=51 from=0 to=3 name=sc
z-op	python run.py opt seed=50 to=1 name=op
