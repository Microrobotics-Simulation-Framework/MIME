e1	python pl.py flow3x.py 'scene=st05 rho=100 dt=.05 e=.5 / scene=st05 rho=100 dt=.05 e=.25 / scene=st05 rho=100 dt=.05 e=.125 / scene=st05 rho=100 dt=.05 e=.0625' json
e2	python pl.py flow3x.py 'scene=st05 rho=1000 dt=.05 e=.25 / scene=st05 rho=1000 dt=.05 e=.125 / scene=st05 rho=100 dt=.025 e=.5 / scene=st05 rho=100 dt=.025 e=.125' json
x	python pl.py flow3x.py 'scene=st05 rho=100 dt=.05 map=path map2=mid sw=.6 / scene=st05 rho=100 dt=.05 map=mid map2=path sw=.6 / scene=st05 rho=100 dt=.05 map=mid / scene=st05 rho=100 dt=.025 map=mid map2=path sw=.6' json
ru	python pl.py rul.py 'scene=st05 rho=100 dt=.05 / scene=st05 rho=100 dt=.025 / scene=st05 rho=1000 dt=.05 / scene=st05 rho=100 dt=.05 e=.125' json
