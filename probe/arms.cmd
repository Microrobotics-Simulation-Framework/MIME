zsd_lead0	python run.py move scene=side end=lead s0=0 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
zsd_lead4	python run.py move scene=side end=lead s0=4 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
zsd_lead8	python run.py move scene=side end=lead s0=8 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
zsd_trail0	python run.py move scene=side end=trail s0=0 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
zsd_trail4	python run.py move scene=side end=trail s0=4 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
zsd_trail8	python run.py move scene=side end=trail s0=8 m=4 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=Z
ztilt001	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.001 kinds=Z && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.001 kinds=Z
ztilt01	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.01 kinds=Z && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.01 kinds=Z
zcomb	python run.py move scene=comb end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z && python run.py move scene=comb end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z
zplate	python run.py move scene=plate end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z && python run.py move scene=plate end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z
zdisc	python run.py move scene=disc end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z && python run.py move scene=disc end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12  kinds=Z
zhl	python run.py move scene=side end=lead s0=0 m=4 Re=10,100 dt=8,12 hh=.5 kinds=Z
zht	python run.py move scene=side end=trail s0=0 m=4 Re=10,100 dt=8,12 hh=.5 kinds=Z
zrn0	python run.py move scene=side end=lead s0=0 m=3 Re=100 dt=8,12 round=.5 kinds=Z
zrn3	python run.py move scene=side end=lead s0=3 m=3 Re=100 dt=8,12 round=.5 kinds=Z
zrn6	python run.py move scene=side end=lead s0=6 m=3 Re=100 dt=8,12 round=.5 kinds=Z
zrn9	python run.py move scene=side end=lead s0=9 m=3 Re=100 dt=8,12 round=.5 kinds=Z
zfar	python run.py still scene=far g=1 m=4 kinds=Z && python run.py still scene=far g=2 m=4 kinds=Z && python run.py still scene=far g=3 m=4 kinds=Z && python run.py still scene=far g=4 m=4 kinds=Z
zfar5	python run.py still scene=far g=5 m=4 kinds=Z && python run.py still scene=far g=6 m=4 kinds=Z && python run.py still scene=far g=7 m=4 kinds=Z && python run.py still scene=far g=8 m=4 kinds=Z
zst_box0	python run.py still scene=box0 g=1 m=3 kinds=Z && python run.py still scene=box0 g=0.1 m=3 kinds=Z && python run.py still scene=box0 g=0.01 m=3 kinds=Z && python run.py still scene=box0 g=0.001 m=3 kinds=Z
zst_box5	python run.py still scene=box5 g=1 m=3 kinds=Z && python run.py still scene=box5 g=0.1 m=3 kinds=Z && python run.py still scene=box5 g=0.01 m=3 kinds=Z && python run.py still scene=box5 g=0.001 m=3 kinds=Z
zst_nook	python run.py still scene=nook g=1 m=3 kinds=Z && python run.py still scene=nook g=0.1 m=3 kinds=Z && python run.py still scene=nook g=0.01 m=3 kinds=Z && python run.py still scene=nook g=0.001 m=3 kinds=Z
zst_pair	python run.py still scene=pair g=1 m=3 kinds=Z && python run.py still scene=pair g=0.1 m=3 kinds=Z && python run.py still scene=pair g=0.01 m=3 kinds=Z && python run.py still scene=pair g=0.001 m=3 kinds=Z
zst_plates	python run.py still scene=plates g=1 m=3 kinds=Z && python run.py still scene=plates g=0.1 m=3 kinds=Z && python run.py still scene=plates g=0.01 m=3 kinds=Z && python run.py still scene=plates g=0.001 m=3 kinds=Z
zst_edge	python run.py still scene=edge g=1 m=3 kinds=Z && python run.py still scene=edge g=0.1 m=3 kinds=Z && python run.py still scene=edge g=0.01 m=3 kinds=Z && python run.py still scene=edge g=0.001 m=3 kinds=Z
zst_blade	python run.py still scene=blade g=1 m=3 kinds=Z && python run.py still scene=blade g=0.1 m=3 kinds=Z
zdf0	python run.py dfilm g=0.3 kap=0 kinds=Z && python run.py dfilm g=0.1 kap=0 kinds=Z && python run.py dfilm g=0.03 kap=0 kinds=Z && python run.py dfilm g=0.01 kap=0 kinds=Z && python run.py dfilm g=0.003 kap=0 kinds=Z && python run.py dfilm g=0.001 kap=0 kinds=Z
zdf4	python run.py dfilm g=0.3 kap=4 kinds=Z && python run.py dfilm g=0.1 kap=4 kinds=Z && python run.py dfilm g=0.03 kap=4 kinds=Z && python run.py dfilm g=0.01 kap=4 kinds=Z && python run.py dfilm g=0.003 kap=4 kinds=Z && python run.py dfilm g=0.001 kap=4 kinds=Z
zdf8	python run.py dfilm g=0.3 kap=8 kinds=Z && python run.py dfilm g=0.1 kap=8 kinds=Z && python run.py dfilm g=0.03 kap=8 kinds=Z && python run.py dfilm g=0.01 kap=8 kinds=Z && python run.py dfilm g=0.003 kap=8 kinds=Z && python run.py dfilm g=0.001 kap=8 kinds=Z
zcond	python run.py cond kinds=Z && python run.py seal kinds=Z
zdcl	python run.py disc a=1 kinds=Z && python run.py disc a=0.3 kinds=Z && python run.py disc a=0.1 kinds=Z && python run.py disc a=0.03 kinds=Z && python run.py disc a=0.01 kinds=Z && python run.py disc a=0.003 kinds=Z
pcd	python run.py disc a=.01 kinds=PC && python run.py disc a=.003 kinds=PC
zrest	python run.py rest scene=side end=lead s0=0 m=6 h=1,.5 kinds=Z && python run.py rest scene=side end=trail s0=0 m=6 h=1,.5 kinds=Z
zng	python run.py still scene=blade g=.1 m=2 ng=10 kinds=Z && python run.py still scene=box5 g=.001 m=2 ng=10 kinds=Z && python run.py dfilm g=.001 kap=8 ng=10 kinds=Z && python run.py move scene=side end=lead s0=0 m=3 Re=100 dt=10,12 ng=10 kinds=Z
