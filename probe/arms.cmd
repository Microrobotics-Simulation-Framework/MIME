thin_25_dt	python scase.py thin_25_dt case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.25 G=40 g=.15 H=.0625 h=.5 dt=.005
thin_25_sh	python scase.py thin_25_sh case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.25 G=40 g=.15 H=.0625 h=.5 dt=.02 rg=1 damp=0
thin_25_h	python scase.py thin_25_h case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.25 G=40 g=.15 H=.0625 h=.25 dt=.02
thin_15_dt	python scase.py thin_15_dt case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.15 G=100 g=.1 H=.0625 h=.5 dt=.005
thin_15_sh	python scase.py thin_15_sh case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.15 G=100 g=.1 H=.0625 h=.5 dt=.02 rg=1 damp=0
thin_15_h	python scase.py thin_15_h case=joint ratio=1 a=2 w=.5 rhob=2 mu=.1 b=.15 G=100 g=.1 H=.0625 h=.25 dt=.02
