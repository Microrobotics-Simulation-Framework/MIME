fc0	python run.py fc0.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.05503 sig=0.1053 g0d=0.6877 p0r=6.081 nu=0.3027 G=1.486 mu=0.8691 tend=2.6 dtmax=.1
gc0	python run.py gc0.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.05503 sig=0.1053 g0d=0.6877 p0r=6.081 nu=0.3027 G=1.486 mu=0.8691 tend=2.6 dtmax=.05 grow=.2
fc1	python run.py fc1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.09879 sig=0.1081 g0d=1.116 p0r=10.38 nu=0.3302 G=1.897 mu=1.811 tend=2.6 dtmax=.1
gc1	python run.py gc1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.09879 sig=0.1081 g0d=1.116 p0r=10.38 nu=0.3302 G=1.897 mu=1.811 tend=2.6 dtmax=.05 grow=.2
fc2	python run.py fc2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1533 sig=0.1383 g0d=0.8098 p0r=7.371 nu=0.2306 G=1.86 mu=0.9268 tend=2.6 dtmax=.1
gc2	python run.py gc2.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1533 sig=0.1383 g0d=0.8098 p0r=7.371 nu=0.2306 G=1.86 mu=0.9268 tend=2.6 dtmax=.05 grow=.2
fc3	python run.py fc3.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1609 sig=0.1401 g0d=1.078 p0r=14.06 nu=0.2297 G=1.442 mu=0.5327 tend=2.6 dtmax=.1
gc3	python run.py gc3.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1609 sig=0.1401 g0d=1.078 p0r=14.06 nu=0.2297 G=1.442 mu=0.5327 tend=2.6 dtmax=.05 grow=.2
fd0a	python run.py fd0a.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.121 sig=0.09425 g0d=0.7999 p0r=4.912 nu=0.2354 G=1.012 mu=0.9521 R2=11.28 G2=1.551 kind=two Hmax=.15 swap=0 tend=2.4 dtmax=.1
fd0b	python run.py fd0b.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.121 sig=0.09425 g0d=0.7999 p0r=4.912 nu=0.2354 G=1.012 mu=0.9521 R2=11.28 G2=1.551 kind=two Hmax=.15 swap=1 tend=2.4 dtmax=.1
fd1a	python run.py fd1a.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1809 sig=0.151 g0d=1.042 p0r=11.38 nu=0.2966 G=2.038 mu=0.5642 R2=9.363 G2=3.611 kind=two Hmax=.15 swap=0 tend=2.4 dtmax=.1
fd1b	python run.py fd1b.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1809 sig=0.151 g0d=1.042 p0r=11.38 nu=0.2966 G=2.038 mu=0.5642 R2=9.363 G2=3.611 kind=two Hmax=.15 swap=1 tend=2.4 dtmax=.1
fo0	python run.py fo0.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.07316 sig=0.1448 g0d=1.013 p0r=17.17 nu=0.2288 G=2.153 mu=0.6419 release=1.938 pull=0.4696 gopen=11 dtmax=.1 dtev=.02
fo1	python run.py fo1.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.1053 sig=0.1567 g0d=1.055 p0r=24.15 nu=0.2238 G=2.438 mu=0.9751 release=1.505 pull=0.4083 gopen=11 dtmax=.1 dtev=.02
nol	python run.py nol.json dt0=.005 grow_t=1.2 budget=2900 log=1 th=0 grow=.3 bR=0.09879 sig=0.1081 g0d=1.116 p0r=10.38 nu=0.3302 G=1.897 mu=1.811 law=0 tend=60
ref_c0	python refr.py cases_f.json ref_c0.json c0
ref_c1	python refr.py cases_f.json ref_c1.json c1
ref_c2	python refr.py cases_f.json ref_c2.json c2
ref_c3	python refr.py cases_f.json ref_c3.json c3
ref_d0	python refr.py cases_f.json ref_d0.json d0
ref_d1	python refr.py cases_f.json ref_d1.json d1
ref_o0	python refr.py cases_f.json ref_o0.json o0
ref_o1	python refr.py cases_f.json ref_o1.json o1
refx_op05	python refr.py cases_x.json refx_op05.json op05
refx_op1	python refr.py cases_x.json refx_op1.json op1
refx_op2	python refr.py cases_x.json refx_op2.json op2
refx_sl05	python refr.py cases_x.json refx_sl05.json sl05
refx_sl2	python refr.py cases_x.json refx_sl2.json sl2
