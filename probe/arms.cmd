re	python sw.py scene=lea,str r=.25 rho=1000,3000 dt=.05,.025
sh	python sw.py scene=sud r=.25 h=.5 rho=100,1000 dt=.05,.025 every=1
of	python sw.py scene=str r=.25 rho=100,1000 dt=.05 off=.37:.21,.12:.46,.62:.71,.87:.96 every=1
sm	python sw.py scene=str r=.25 rho=100,1000 dt=.00625 every=1
op	python sw.py scene=mov,til,gra,two r=.25 rho=10,100 dt=.05,.025 every=1
