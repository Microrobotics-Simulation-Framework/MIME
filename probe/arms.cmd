s2	python run.py s2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 tend=2.2 dtmax=.2
s1	python run.py s1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 tend=2.2 dtmax=.1
s05	python run.py s05.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 tend=2.2 dtmax=.05
s025	python run.py s025.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 tend=2.2 dtmax=.025
h1	python run.py h1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.05 tend=2.4 grow=.3 dtmax=.1
h05	python run.py h05.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.05 tend=2.4 grow=.3 dtmax=.05
hf	python run.py hf.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.05 tend=2.4 grow=.15 dtmax=.1 Hbmax=.06
op05	python run.py op05.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=.05 release=3 pull=.2 dtmax=.2 dtev=.05 gopen=11
op1	python run.py op1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=.1 release=3 pull=.2 dtmax=.2 dtev=.05 gopen=11
op2	python run.py op2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=.2 release=3 pull=.2 dtmax=.2 dtev=.05 gopen=11
two1	python run.py two1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two tend=2.1 dtmax=.15
two2	python run.py two2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 tend=2 dtmax=.15
two2s	python run.py two2s.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 swap=1 kind=two R2=9 G2=2 tend=2 dtmax=.15
two2sl	python run.py two2sl.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 side=.01 sidet=1.5 tend=2.5 dtmax=.15 dtev=.15
two2o	python run.py two2o.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 release=1.5 dtmax=.15 dtev=.1 gopen=7
two1b	python run.py two1b.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two tend=20 grow_t=2
hard	python run.py hard.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.4 tend=2.5 grow=.3 dtmax=.2
hardf	python run.py hardf.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.4 tend=2.5 grow=.2 dtmax=.2 Hbmax=.06
r02	python run.py r02.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.02 tend=2.4 grow=.35 dtmax=.1
r01	python run.py r01.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.01 tend=2.4 grow=.35 dtmax=.1
thr5	python run.py thr5.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 film=0 q=1 rho=1 vn=.1 dtabs=.5 steps=320
thr25	python run.py thr25.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 film=0 q=1 rho=1 vn=.1 dtabs=.25 steps=640
thrr	python run.py thrr.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 film=0 q=1 rho=1 vn=.03 dtabs=20 steps=400 G=1
thrs	python run.py thrs.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 film=0 q=1 rho=1 vn=.05 vt=.05 muf=.3 ktr=1 dtabs=.5 steps=320
thr2	python run.py thr2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two film=0 q=1 rho=1 vn=.05 dtabs=1 steps=130 guide=0
thr2r	python run.py thr2r.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 dtabs=1 steps=130 guide=0
ho9	python run.py ho9.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 clamp=1 side=0.27 muf=.3 ktr=1 sidet=5 tend=105 dtmax=1 dtev=8
ho11	python run.py ho11.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 clamp=1 side=0.33 muf=.3 ktr=1 sidet=5 tend=105 dtmax=1 dtev=8
ho0	python run.py ho0.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 clamp=1 side=.27 sidet=5 tend=30 dtmax=1 dtev=1
sl05	python run.py sl05.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.05 side=.01 sidet=3 tend=4 dtmax=.2 dtev=.05
spin	python run.py spin.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 side=.1 sidet=3 tend=8 dtmax=.2 dtev=.1
