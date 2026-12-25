sd_lead0	python run.py move scene=side end=lead s0=0 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_lead3	python run.py move scene=side end=lead s0=3 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_lead6	python run.py move scene=side end=lead s0=6 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_lead9	python run.py move scene=side end=lead s0=9 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_trail0	python run.py move scene=side end=trail s0=0 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_trail3	python run.py move scene=side end=trail s0=3 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_trail6	python run.py move scene=side end=trail s0=6 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_trail9	python run.py move scene=side end=trail s0=9 m=3 Re=1,10,100,1000 dt=4,6,8,10,12 kinds=PC
sd_q	python run.py move scene=side end=lead s0=0 m=3 Re=1,100 dt=6,8,10 kinds=Q && python run.py move scene=side end=trail s0=0 m=3 Re=1,100 dt=6,8,10 kinds=Q
ctl	python run.py move scene=side s0=0 m=6 Re=1,10,100,1000 dt=6,10 shift=.5 kinds=PC
tilt0001	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.0001 kinds=PC && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.0001 kinds=PC
tilt001	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.001 kinds=PC && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.001 kinds=PC
tilt01	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.01 kinds=PC && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.01 kinds=PC
tilt1	python run.py move scene=tilt end=lead s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.1 kinds=PC && python run.py move scene=tilt end=trail s0=0 m=2 Re=10,100 dt=4,6,8,10,12 ang=.1 kinds=PC
comb	python run.py move scene=comb end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC && python run.py move scene=comb end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC
plate	python run.py move scene=plate end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC && python run.py move scene=plate end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC
disc	python run.py move scene=disc end=lead s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC && python run.py move scene=disc end=trail s0=0 m=3 Re=10,100 dt=4,6,8,10,12 kinds=PC
spinP	python run.py spin kind=P n=16,64,256,1024 Re=100 seed=0 && python run.py spin kind=P n=16,64,256 Re=100 seed=1
spinC	python run.py spin kind=C n=16,64,256,1024 Re=100 seed=0 && python run.py spin kind=C n=16,64,256 Re=100 seed=1
far1	python run.py still scene=far g=1 m=4 && python run.py still scene=far g=2 m=4
far3	python run.py still scene=far g=3 m=4 && python run.py still scene=far g=4 m=4
far5	python run.py still scene=far g=5 m=4 && python run.py still scene=far g=6 m=4
far7	python run.py still scene=far g=7 m=4 && python run.py still scene=far g=8 m=4
st_box0	python run.py still scene=box0 g=1 m=3 && python run.py still scene=box0 g=0.1 m=3 && python run.py still scene=box0 g=0.01 m=3 && python run.py still scene=box0 g=0.001 m=3
st_box5	python run.py still scene=box5 g=1 m=3 && python run.py still scene=box5 g=0.1 m=3 && python run.py still scene=box5 g=0.01 m=3 && python run.py still scene=box5 g=0.001 m=3
st_nook	python run.py still scene=nook g=1 m=3 && python run.py still scene=nook g=0.1 m=3 && python run.py still scene=nook g=0.01 m=3 && python run.py still scene=nook g=0.001 m=3
st_pair	python run.py still scene=pair g=1 m=3 && python run.py still scene=pair g=0.1 m=3 && python run.py still scene=pair g=0.01 m=3 && python run.py still scene=pair g=0.001 m=3
st_plates	python run.py still scene=plates g=1 m=3 && python run.py still scene=plates g=0.1 m=3 && python run.py still scene=plates g=0.01 m=3 && python run.py still scene=plates g=0.001 m=3
st_edge	python run.py still scene=edge g=1 m=3 && python run.py still scene=edge g=0.1 m=3 && python run.py still scene=edge g=0.01 m=3 && python run.py still scene=edge g=0.001 m=3
st_blade	python run.py still scene=blade g=1 m=3 && python run.py still scene=blade g=0.1 m=3
df0	python run.py dfilm g=0.3 kap=0 && python run.py dfilm g=0.1 kap=0 && python run.py dfilm g=0.03 kap=0 && python run.py dfilm g=0.01 kap=0 && python run.py dfilm g=0.003 kap=0 && python run.py dfilm g=0.001 kap=0
df4	python run.py dfilm g=0.3 kap=4 && python run.py dfilm g=0.1 kap=4 && python run.py dfilm g=0.03 kap=4 && python run.py dfilm g=0.01 kap=4 && python run.py dfilm g=0.003 kap=4 && python run.py dfilm g=0.001 kap=4
df8	python run.py dfilm g=0.3 kap=8 && python run.py dfilm g=0.1 kap=8 && python run.py dfilm g=0.03 kap=8 && python run.py dfilm g=0.01 kap=8 && python run.py dfilm g=0.003 kap=8 && python run.py dfilm g=0.001 kap=8
df16	python run.py dfilm g=0.3 kap=16 && python run.py dfilm g=0.1 kap=16 && python run.py dfilm g=0.03 kap=16 && python run.py dfilm g=0.01 kap=16 && python run.py dfilm g=0.003 kap=16 && python run.py dfilm g=0.001 kap=16
cond	python run.py cond
seal	python run.py seal kinds=PQBC
dcl	python run.py disc a=1 && python run.py disc a=.3 && python run.py disc a=.1 && python run.py disc a=.03
ng	python run.py still scene=blade g=.1 m=2 ng=10 && python run.py still scene=box5 g=.001 m=2 ng=10 && python run.py dfilm g=.001 kap=0 ng=10 && python run.py dfilm g=.001 kap=8 ng=10 && python run.py move scene=side end=lead s0=0 m=3 Re=100 dt=10,12 kinds=PC ng=10 && python run.py move scene=side end=trail s0=0 m=3 Re=100 dt=10,12 kinds=PC ng=10
