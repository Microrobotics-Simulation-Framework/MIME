ra	python run.py ra.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.2 dtmax=.1 acc=0
rb	python run.py rb.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.1 dtmax=.02
rc	python run.py rc.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=.5 grow_t=1.2 dtmax=.1
rd	python run.py rd.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.2 dtmax=.1 tol=1e-6
re	python run.py re.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.2 dtmax=.1 inert=1e-5
rf	python run.py rf.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.2 dtmax=.1 m=4
rg	python run.py rg.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.35 th=0 grow_t=1.2 dtmax=.1 inert=1e-11
rh	python run.py rh.json dt0=.005 budget=2900 log=1 bR=.02 tend=1 grow=.2 th=0 grow_t=1.2 dtmax=.1
two2s	python run.py two2s.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 swap=1 kind=two R2=9 G2=2 tend=2 dtmax=.15
tr0	python run.py tr0.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 guide=0 dtabs=.25 steps=520
tr1	python run.py tr1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 guide=0 dtabs=.5 steps=260 acc=0
tr2	python run.py tr2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 guide=0 dtabs=.5 steps=260 vt=.01
tr3	python run.py tr3.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 guide=0 dtabs=.25 steps=520 vt=.05 vn=.02
