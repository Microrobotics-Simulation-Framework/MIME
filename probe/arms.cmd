held	python run6.py held.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.02 clamp=2
held1	python run6.py held1.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.01 clamp=2 grow=.45
b03	python run6.py b03.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.03 tend=1
b04	python run6.py b04.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.04 tend=1
rea	python run6.py rea.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.02 reach=.3 tend=1
off	python run6.py off.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.02 ang=.01 tend=1
nol	python run6.py nol.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.02 law=0 tend=1
two3	python run6.py two3.json dt0=.005 budget=2900 log=1 th=0 grow_t=1.2 dtmax=.1 grow=.35 tend=2.3 bR=.03 kind=two Hmax=.15 tend=1
