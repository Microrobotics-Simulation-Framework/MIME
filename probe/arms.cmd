two1	python run.py two1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two tend=2.1 dtmax=.15
two2	python run.py two2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 tend=2 dtmax=.15
two2s	python run.py two2s.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 swap=1 kind=two R2=9 G2=2 tend=2 dtmax=.15
two2sl	python run.py two2sl.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 side=.01 sidet=1.5 tend=2.5 dtmax=.15 dtev=.15
two2o	python run.py two2o.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 release=1.5 dtmax=.15 dtev=.1 gopen=7
two1b	python run.py two1b.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two tend=20 grow_t=2
thr2	python run.py thr2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two film=0 q=1 rho=1 vn=.05 dtabs=1 steps=130 guide=0
thr2r	python run.py thr2r.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 kind=two R2=9 G2=2 film=0 q=1 rho=1 vn=.05 vt=.05 dtabs=1 steps=130 guide=0
two2f	python run.py two2f.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.2 kind=two R2=9 G2=2 tend=2 dtmax=.1
two5	python run.py two5.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 Hmax=.15 th=.5 kind=two tend=20 grow_t=2
spin2	python run.py spin2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 bR=.2 side=.03 sidet=3 tend=5 dtmax=.2 dtev=.05 half_=3 grow=.15
