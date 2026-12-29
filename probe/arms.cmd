p0	python sw.py scene=tny,bal rho=1000 dt=.05 strike=1 look=0:0:0,least every=1 T=.5
p1	python sw.py scene=elp,spb rho=1000 dt=.05 strike=1 look=0:0:0,least every=1 T=.5
p2	python sw.py scene=tny,bal rho=1000,100 dt=.05 look=least h=.5 every=1 T=.5
p3	python sw.py scene=tny,bal rho=100 dt=.05 strike=1 look=0:0:0,least every=1 T=.5
