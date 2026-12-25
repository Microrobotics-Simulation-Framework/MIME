sl	python run.py move scene=side end=lead s0=0 m=6 Re=10,100 dt=8,10,12 kinds=S
sl6	python run.py move scene=side end=lead s0=6 m=6 Re=10,100 dt=8,10,12 kinds=S
sr	python run.py move scene=side end=trail s0=0 m=6 Re=10,100 dt=8,10,12 kinds=S
sr6	python run.py move scene=side end=trail s0=6 m=6 Re=10,100 dt=8,10,12 kinds=S
rn0	python run.py move scene=side end=lead s0=0 m=3 Re=100 dt=8,12 kinds=PC round=.5
rn3	python run.py move scene=side end=lead s0=3 m=3 Re=100 dt=8,12 kinds=PC round=.5
rn6	python run.py move scene=side end=lead s0=6 m=3 Re=100 dt=8,12 kinds=PC round=.5
rn9	python run.py move scene=side end=lead s0=9 m=3 Re=100 dt=8,12 kinds=PC round=.5
rh0	python run.py move scene=side end=lead s0=0 m=3 Re=100 dt=8,12 kinds=PC round=.5 hh=.5
rh3	python run.py move scene=side end=lead s0=3 m=3 Re=100 dt=8,12 kinds=PC round=.5 hh=.5
rh6	python run.py move scene=side end=lead s0=6 m=3 Re=100 dt=8,12 kinds=PC round=.5 hh=.5
sq	python run.py seal kinds=PCS && python run.py still scene=blade g=1 m=3 kinds=PCS && python run.py still scene=edge g=1 m=3 kinds=PCS && python run.py still scene=edge g=.1 m=3 kinds=PCS
sf	python run.py still scene=far g=1 m=4 kinds=PCS && python run.py still scene=far g=2 m=4 kinds=PCS && python run.py still scene=far g=3 m=4 kinds=PCS && python run.py still scene=far g=4 m=4 kinds=PCS && python run.py still scene=pair g=1 m=3 kinds=PCS && python run.py still scene=box5 g=.1 m=3 kinds=PCS
