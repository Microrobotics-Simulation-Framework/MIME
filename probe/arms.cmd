ydcl	python run.py disc a=1 kinds=PZY && python run.py disc a=0.3 kinds=PZY && python run.py disc a=0.2 kinds=PZY && python run.py disc a=0.1 kinds=PZY && python run.py disc a=0.05 kinds=PZY && python run.py disc a=0.02 kinds=PZY && python run.py disc a=0.005 kinds=PZY
yfar9	python run.py still scene=far g=9 m=4 kinds=PZY && python run.py still scene=far g=10 m=4 kinds=PZY
yfar11	python run.py still scene=far g=11 m=4 kinds=PZY && python run.py still scene=far g=12 m=4 kinds=PZY
yfar13	python run.py still scene=far g=13 m=4 kinds=PZY && python run.py still scene=far g=14 m=4 kinds=PZY
yfar15	python run.py still scene=far g=15 m=4 kinds=PZY && python run.py still scene=far g=16 m=4 kinds=PZY
yst_box0	python run.py still scene=box0 g=1 m=3 kinds=Y && python run.py still scene=box0 g=0.1 m=3 kinds=Y && python run.py still scene=box0 g=0.01 m=3 kinds=Y && python run.py still scene=box0 g=0.001 m=3 kinds=Y
yst_box5	python run.py still scene=box5 g=1 m=3 kinds=Y && python run.py still scene=box5 g=0.1 m=3 kinds=Y && python run.py still scene=box5 g=0.01 m=3 kinds=Y && python run.py still scene=box5 g=0.001 m=3 kinds=Y
yst_nook	python run.py still scene=nook g=1 m=3 kinds=Y && python run.py still scene=nook g=0.1 m=3 kinds=Y && python run.py still scene=nook g=0.01 m=3 kinds=Y && python run.py still scene=nook g=0.001 m=3 kinds=Y
yst_pair	python run.py still scene=pair g=1 m=3 kinds=Y && python run.py still scene=pair g=0.1 m=3 kinds=Y && python run.py still scene=pair g=0.01 m=3 kinds=Y && python run.py still scene=pair g=0.001 m=3 kinds=Y
yst_plates	python run.py still scene=plates g=1 m=3 kinds=Y && python run.py still scene=plates g=0.1 m=3 kinds=Y && python run.py still scene=plates g=0.01 m=3 kinds=Y && python run.py still scene=plates g=0.001 m=3 kinds=Y
yst_edge	python run.py still scene=edge g=1 m=3 kinds=Y && python run.py still scene=edge g=0.1 m=3 kinds=Y && python run.py still scene=edge g=0.01 m=3 kinds=Y && python run.py still scene=edge g=0.001 m=3 kinds=Y
yst_blade	python run.py still scene=blade g=1 m=3 kinds=Y && python run.py still scene=blade g=0.1 m=3 kinds=Y
ysd_lead12	python run.py move scene=side end=lead s0=12 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_lead15	python run.py move scene=side end=lead s0=15 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_lead18	python run.py move scene=side end=lead s0=18 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_lead21	python run.py move scene=side end=lead s0=21 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_trail12	python run.py move scene=side end=trail s0=12 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_trail15	python run.py move scene=side end=trail s0=15 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_trail18	python run.py move scene=side end=trail s0=18 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ysd_trail21	python run.py move scene=side end=trail s0=21 m=3 Re=10,100 dt=8,10,12 kinds=PZY
ydf0	python run.py dfilm g=0.3 kap=0 kinds=Y && python run.py dfilm g=0.1 kap=0 kinds=Y && python run.py dfilm g=0.03 kap=0 kinds=Y && python run.py dfilm g=0.01 kap=0 kinds=Y && python run.py dfilm g=0.003 kap=0 kinds=Y && python run.py dfilm g=0.001 kap=0 kinds=Y
ydf4	python run.py dfilm g=0.3 kap=4 kinds=Y && python run.py dfilm g=0.1 kap=4 kinds=Y && python run.py dfilm g=0.03 kap=4 kinds=Y && python run.py dfilm g=0.01 kap=4 kinds=Y && python run.py dfilm g=0.003 kap=4 kinds=Y && python run.py dfilm g=0.001 kap=4 kinds=Y
ycond	python run.py cond kinds=Y && python run.py seal kinds=Y
yplate	python run.py move scene=plate end=lead s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y && python run.py move scene=plate end=trail s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y
ydisc	python run.py move scene=disc end=lead s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y && python run.py move scene=disc end=trail s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y
ycomb	python run.py move scene=comb end=lead s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y && python run.py move scene=comb end=trail s0=0 m=3 Re=10,100 dt=8,10,12 kinds=Y
ztiny	python run.py move scene=side end=lead s0=0 m=1 Re=100 dt=14 kinds=PZY && python run.py move scene=side end=lead s0=2 m=1 Re=100 dt=14 kinds=PZY && python run.py move scene=side end=lead s0=5 m=1 Re=100 dt=14 kinds=PZY
