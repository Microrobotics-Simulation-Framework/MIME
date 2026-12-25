rl	python run.py rest scene=side end=lead s0=0 m=6 kinds=PC
rt	python run.py rest scene=side end=trail s0=0 m=6 kinds=PC
rd	python run.py rest scene=disc end=lead s0=0 m=4 kinds=PC && python run.py rest scene=plate end=lead s0=0 m=4 kinds=PC
hl	python run.py move scene=side end=lead s0=0 m=4 Re=10,100 dt=8,10,12 kinds=PC hh=.5
ht	python run.py move scene=side end=trail s0=0 m=4 Re=10,100 dt=8,10,12 kinds=PC hh=.5
ql	python run.py move scene=side end=lead s0=0 m=4 Re=10,100 dt=8,12 kinds=PC hh=.25
qt	python run.py move scene=side end=trail s0=0 m=4 Re=10,100 dt=8,12 kinds=PC hh=.25
