st2	python run.py st2.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 tend=2.6 dtmax=.2
st1	python run.py st1.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 tend=2.6 dtmax=.1
st05	python run.py st05.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 tend=2.6 dtmax=.05
smc	python run.py smc.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 tend=2.6 dtmax=.1 grow=.3 Hs=10 Hbmax=.15
smf	python run.py smf.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 tend=2.6 dtmax=.1 grow=.12 Hbmax=.07 Hmax=.08
ht2	python run.py ht2.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 tend=2.8 dtmax=.2
ht1	python run.py ht1.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 tend=2.8 dtmax=.1
ht05	python run.py ht05.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 tend=2.8 dtmax=.05
hmc	python run.py hmc.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 tend=2.8 dtmax=.1 grow=.3 Hs=10 Hbmax=.15
hmf	python run.py hmf.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 tend=2.8 dtmax=.1 grow=.12 Hbmax=.07 Hmax=.08
sth0	python run.py sth0.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=2.6 dtmax=.1 th=0
sth5	python run.py sth5.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=2.6 dtmax=.1 th=.5
sm4	python run.py sm4.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=2.6 dtmax=.1 m=4
big	python run.py big.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=6 grow_t=2
grow	python run.py grow.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=6
nolaw	python run.py nolaw.json dt0=.01 grow_t=1.2 budget=3000 log=1 tend=30 grow_t=1.2 law=0
nolawdry	python run.py nolawdry.json dt0=.01 grow_t=1.2 budget=3000 log=1 law=0 film=0 rho=950 dtabs=20 steps=2000
rig1	python run.py rig1.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=0.0632456 tend=2 dtmax=.1
rig2	python run.py rig2.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=0.02 tend=2 dtmax=.1
rig3	python run.py rig3.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=0.00632456 tend=2 dtmax=.1
rig4	python run.py rig4.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=0.002 tend=2 dtmax=.1
op05	python run.py op05.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 release=3 pull=.2 dtmax=.2 dtev=.1 gopen=11
op2	python run.py op2.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.2 release=3 pull=.2 dtmax=.2 dtev=.1 gopen=11
two	python run.py two.json dt0=.01 grow_t=1.2 budget=3000 log=1 kind=two tend=2.6 dtmax=.15
twou	python run.py twou.json dt0=.01 grow_t=1.2 budget=3000 log=1 kind=two R2=9 G2=2 tend=2.6 dtmax=.15
twos	python run.py twos.json dt0=.01 grow_t=1.2 budget=3000 log=1 kind=two R2=9 G2=2 swap=1 tend=2.6 dtmax=.15
sl05	python run.py sl05.json dt0=.01 grow_t=1.2 budget=3000 log=1 bR=.05 side=.01 sidet=3 tend=4 dtmax=.2 dtev=.05
sl2	python run.py sl2.json dt0=.01 grow_t=1.2 budget=3000 log=1 side=.01 sidet=3 tend=4 dtmax=.2 dtev=.05
ho9	python run.py ho9.json dt0=.01 grow_t=1.2 budget=3000 log=1 side=0.27 muf=.3 ktr=1 sidet=5 tend=105 dtmax=1 dtev=8
ho11	python run.py ho11.json dt0=.01 grow_t=1.2 budget=3000 log=1 side=0.33 muf=.3 ktr=1 sidet=5 tend=105 dtmax=1 dtev=8
ho0	python run.py ho0.json dt0=.01 grow_t=1.2 budget=3000 log=1 side=.27 sidet=5 tend=105 dtmax=1 dtev=8
