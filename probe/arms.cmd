sh1	python sw.py scene=spb rho=100,1000 dt=.05,.025 h=.5
sh2	python sw.py scene=spb rho=1000 dt=.0125 h=.5
sh3	python sw.py scene=spb rho=1000 dt=.025 nq=16,12 lm=.00625,.001
sh4	python sw.py scene=mov,sof rho=1000 dt=.025 h=.5
