f1	python fsw.py scene=str,sud,wa1 rho=100 dt=.05,.025
f2	python fsw.py scene=str,sud,wa1 rho=1000 dt=.05,.025
f3	python fsw.py scene=clo,two rho=100,1000 dt=.05
f4	python fsw.py scene=frb,frp,til,wa05 rho=1000 dt=.05,.025
f5	python fsw.py scene=frb,frp,til,wa05 rho=100 dt=.05,.025
sf2	python sub.py out.json blur=.1 spread=.001
sf3	python sub.py out.json blur=.1 spread=.001 hc=.125 dt=.05
