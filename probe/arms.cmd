k_rod	python acase.py k_rod case=rod h=.5 H=.25 dt=.02
k_L	python acase.py k_L case=L h=.5 H=.25 dt=.02
k_two	python acase.py k_two case=two h=.5 H=.25 dt=.02
k_joint	python joint.py k_joint ratio=1e6 h=1 H=.2 dt=0.08,ratio=1e6 h=1 H=.2 dt=0.04,ratio=1e6 h=1 H=.2 dt=0.02
