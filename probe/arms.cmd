t01	python -W ignore bend.py out_t01 T7 .5 1,2,4 .01,1 lam=1.5 nq=7
t02	python -W ignore bend.py out_t02 T7 .5 1,2,4 .01,1 lam=1e3 nq=7
t03	python -W ignore bend.py out_t03 T7 .2 1,2,4 .01,3 lam=1.5 nq=7
t04	python -W ignore bend.py out_t04 T7 .2 1,2,4 .01,3 lam=1e3 nq=7
t05	python -W ignore bend.py out_t05 T7 .1 1,2,4 .01,3 lam=1.5 nq=7
t06	python -W ignore bend.py out_t06 T7 .1 1,2,4 .01,3 lam=1e3 nq=7
t07	python -W ignore bend.py out_t07 T7 .05 1,2,4 .01,3 lam=1.5 nq=7
t08	python -W ignore bend.py out_t08 T7 .05 1,2,4 .01,3 lam=1e3 nq=7
t09	python -W ignore bend.py out_t09 T7 .02 1,2,4 .01,3 lam=1.5 nq=7
t10	python -W ignore bend.py out_t10 T7 .02 1,2,4 .01,3 lam=1e3 nq=7
t11	python -W ignore bend.py out_t11 T7 .1 1,2,4 .01,3 lam=1.5 nq=7 asp=4
t12	python -W ignore bend.py out_t12 T7 .1 1,2,4 .01,3 lam=1e3 nq=7 asp=4
t13	python -W ignore bend.py out_t13 T7 .05 1,2,4 .01,3 lam=1.5 nq=7 asp=4
t14	python -W ignore bend.py out_t14 T7 .05 1,2,4 .01,3 lam=1e3 nq=7 asp=4
t15	python -W ignore bend.py out_t15 T7 .02 1,2,4 .01,3 lam=1.5 nq=7 asp=4
t16	python -W ignore bend.py out_t16 T7 .02 1,2,4 .01,3 lam=1e3 nq=7 asp=4
t17	python -W ignore bend.py out_t17 T7 .1 1,2,4 .01,3 lam=1.5 nq=7 jit=.25
t18	python -W ignore bend.py out_t18 T7 .1 1,2,4 .01,3 lam=1e3 nq=7 jit=.25
t19	python -W ignore bend.py out_t19 T7 .05 1,2,4 .01,3 lam=1.5 nq=7 jit=.25
t20	python -W ignore bend.py out_t20 T7 .05 1,2,4 .01,3 lam=1e3 nq=7 jit=.25
t21	python -W ignore bend.py out_t21 T7 .02 1,2,4 .01,3 lam=1.5 nq=7 jit=.25
t22	python -W ignore bend.py out_t22 T7 .02 1,2,4 .01,3 lam=1e3 nq=7 jit=.25
f01	python -W ignore dyn.py swing out_f01 nq=7 rho=.333333333333333333 N=46 per=6 t=.05 / rule=R / rule=F / rule=M
f02	python -W ignore dyn.py swing out_f02 nq=7 rho=.333333333333333333 N=46 per=6 t=.4 / rule=R / rule=F / rule=M
f03	python -W ignore dyn.py swing out_f03 nq=7 rho=.333333333333333333 N=46 per=6 t=.2 lam=20 jit=.2 / rule=R / rule=F / rule=M
f04	python -W ignore dyn.py swing out_f04 nq=7 rho=.333333333333333333 N=46 per=6 t=.1 ny=2 jit=.2 lam=20 / rule=R / rule=F / rule=M
f05	python -W ignore dyn.py swing out_f05 nq=7 rho=.333333333333333333 N=46 per=6 t=.05 mode=1 / rule=R / rule=F / rule=M
f06	python -W ignore dyn.py swing out_f06 nq=7 rho=.333333333333333333 N=46 per=6 t=.2 mode=1 lam=20 / rule=R / rule=F / rule=M
f07	python -W ignore dyn.py swing out_f07 nq=7 rho=.333333333333333333 per=5 t=.1 / N=23 / N=46 / N=92 / N=184 / N=368 rule=M / N=23 rule=F / N=46 rule=F / N=92 rule=F
f08	python -W ignore dyn.py swing out_f08 nq=7 rho=.333333333333333333 N=46 per=3 t=.05 rule=R / ax=0 / ax=.001 / ax=.0001
f09	python -W ignore dyn.py swing out_f09 nq=7 rho=.333333333333333333 N=46 per=3 t=.05 rule=F / ax=0 / ax=.001 / ax=.0001
f10	python -W ignore dyn.py swing out_f10 nq=7 rho=.333333333333333333 N=46 per=3 t=.05 rule=M / ax=0 / ax=.001 / ax=.0001
f11	python -W ignore dyn.py swing out_f11 nq=7 rho=.333333333333333333 N=46 per=6 t=.1 vary=1 / sc=0 / sc=1 / sc=2 / rule=F / rule=M
f12	python -W ignore dyn.py swing out_f12 nq=7 rho=.333333333333333333 N=46 per=6 t=.1 vary=2 / sc=0 / sc=1 / sc=2 / rule=F / rule=M
f13	python -W ignore dyn.py swing out_f13 nq=7 rho=.333333333333333333 N=46 per=6 t=.1 vary=3 / sc=0 / sc=1 / sc=2 / rule=F / rule=M
f14	python -W ignore dyn.py crush out_f14 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=1.5 dt=0.15 / rule=R / rule=F / rule=R rho=0
f15	python -W ignore dyn.py crush out_f15 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=1.5 dt=0.07 / rule=R / rule=F / rule=R rho=0
f16	python -W ignore dyn.py crush out_f16 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=1.5 dt=0.03 / rule=R / rule=F / rule=R rho=0
f17	python -W ignore dyn.py crush out_f17 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=20 dt=0.15 / rule=R / rule=F / rule=R rho=0
f18	python -W ignore dyn.py crush out_f18 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=20 dt=0.07 / rule=R / rule=F / rule=R rho=0
f19	python -W ignore dyn.py crush out_f19 nq=7 rho=.333333333333333333 T=4 H=.15 v=2 lam=20 dt=0.03 / rule=R / rule=F / rule=R rho=0
f20	python -W ignore dyn.py crush out_f20 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=1.5 dt=0.15 / rule=R / rule=F / rule=R rho=0
f21	python -W ignore dyn.py crush out_f21 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=1.5 dt=0.07 / rule=R / rule=F / rule=R rho=0
f22	python -W ignore dyn.py crush out_f22 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=1.5 dt=0.03 / rule=R / rule=F / rule=R rho=0
f23	python -W ignore dyn.py crush out_f23 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=20 dt=0.15 / rule=R / rule=F / rule=R rho=0
f24	python -W ignore dyn.py crush out_f24 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=20 dt=0.07 / rule=R / rule=F / rule=R rho=0
f25	python -W ignore dyn.py crush out_f25 nq=7 rho=.333333333333333333 T=4 H=.15 v=3 lam=20 dt=0.03 / rule=R / rule=F / rule=R rho=0
f26	python -W ignore dyn.py crush out_f26 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=1.5 dt=0.15 / rule=R / rule=F / rule=R rho=0
f27	python -W ignore dyn.py crush out_f27 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=1.5 dt=0.07 / rule=R / rule=F / rule=R rho=0
f28	python -W ignore dyn.py crush out_f28 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=1.5 dt=0.03 / rule=R / rule=F / rule=R rho=0
f29	python -W ignore dyn.py crush out_f29 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=20 dt=0.15 / rule=R / rule=F / rule=R rho=0
f30	python -W ignore dyn.py crush out_f30 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=20 dt=0.07 / rule=R / rule=F / rule=R rho=0
f31	python -W ignore dyn.py crush out_f31 nq=7 rho=.333333333333333333 T=4 H=.15 v=5 lam=20 dt=0.03 / rule=R / rule=F / rule=R rho=0
f32	python -W ignore dyn.py crush out_f32 nq=7 rho=.333333333333333333 T=4 H=.15 v=1.2 dt=.005 rule=M /  / dt=.01
f33	python -W ignore dyn.py crush out_f33 nq=7 rho=.333333333333333333 T=4 H=.15 v=1.2 / dt=.15 / dt=.07 / dt=.03 / dt=.015 / dt=.15 rule=F / dt=.07 rule=F / dt=.03 rule=F / dt=.015 rule=F
f34	python -W ignore dyn.py ring out_f34 nq=7 rho=.333333333333333333 soft=1e-1 dt=1 n=60 v=.5 lam=20 / rule=R / rule=F / rule=M
f35	python -W ignore dyn.py ring out_f35 nq=7 rho=.333333333333333333 soft=1e-2 dt=1 n=60 v=.5 lam=20 / rule=R / rule=F / rule=M
f36	python -W ignore dyn.py ring out_f36 nq=7 rho=.333333333333333333 soft=1e-3 dt=1 n=60 v=.5 lam=20 / rule=R / rule=F / rule=M
f37	python -W ignore dyn.py ring out_f37 nq=7 rho=.333333333333333333 soft=1e-6 dt=1 n=60 v=.5 lam=20 / rule=R / rule=F / rule=M
f38	python -W ignore dyn.py ring out_f38 nq=7 rho=.333333333333333333 v=0 spin=1 dt=.1 n=40 rule=R / soft=1 / soft=1e-2 / soft=1e-4 / soft=1e-6 / soft=1e-8 / soft=1e-10 / soft=1e-12 / soft=0
f39	python -W ignore dyn.py turn out_f39 nq=7 rho=.333333333333333333 N=60 per=10 spin=.77 t=.1 / rule=R / rule=F / rule=M
f40	python -W ignore dyn.py turn out_f40 nq=7 rho=.333333333333333333 N=120 per=10 spin=.77 t=.1 / rule=R / rule=F / rule=M
f41	python -W ignore dyn.py turn out_f41 nq=7 rho=.333333333333333333 N=960 per=10 spin=.77 t=.1 rule=M /
f42	python -W ignore dyn.py turn out_f42 nq=7 rho=.333333333333333333 N=60 per=10 spin=.2 t=.1 / rule=R / rule=F / rule=M
f43	python -W ignore dyn.py turn out_f43 nq=7 rho=.333333333333333333 N=960 per=10 spin=.2 t=.1 rule=M /
