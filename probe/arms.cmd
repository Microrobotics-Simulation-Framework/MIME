g01	python -W ignore dyn.py swing out_f01 nq=7 rho=.333333333333333333 N=46 per=5 t=.2 / rule=R / rule=F / rule=M
g02	python -W ignore dyn.py swing out_f02 nq=7 rho=.333333333333333333 N=46 per=5 t=.05 / rule=R / rule=F / rule=M
g03	python -W ignore dyn.py swing out_f03 nq=7 rho=.333333333333333333 N=46 per=5 t=.025 / rule=R / rule=F / rule=M
g04	python -W ignore dyn.py swing out_f04 nq=7 rho=.333333333333333333 N=46 per=5 t=.2 lam=1e3 / rule=R / rule=F / rule=M
g05	python -W ignore dyn.py swing out_f05 nq=7 rho=.333333333333333333 N=46 per=5 t=.1 asp=2 jit=.2 lam=5 / rule=R / rule=F / rule=M
g06	python -W ignore dyn.py swing out_f06 nq=7 rho=.333333333333333333 N=23 per=5 t=.05 / rule=R / rule=F / rule=M
g07	python -W ignore dyn.py swing out_f07 nq=7 rho=.333333333333333333 N=23 per=4 t=.05 rule=R / ax=0 / ax=.001 / ax=.0003
g08	python -W ignore dyn.py swing out_f08 nq=7 rho=.333333333333333333 N=23 per=4 t=.05 rule=F / ax=0 / ax=.001 / ax=.0003
g09	python -W ignore dyn.py swing out_f09 nq=7 rho=.333333333333333333 N=23 per=4 t=.05 rule=M / ax=0 / ax=.001 / ax=.0003
g10	python -W ignore dyn.py crush out_f10 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=3 dt=0.12 / rule=R / rule=F / rule=M
g11	python -W ignore dyn.py crush out_f11 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=3 dt=0.06 / rule=R / rule=F / rule=M
g12	python -W ignore dyn.py crush out_f12 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=3 dt=0.02 / rule=R / rule=F / rule=M
g13	python -W ignore dyn.py crush out_f13 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=50 dt=0.12 / rule=R / rule=F / rule=M
g14	python -W ignore dyn.py crush out_f14 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=50 dt=0.06 / rule=R / rule=F / rule=M
g15	python -W ignore dyn.py crush out_f15 nq=7 rho=.333333333333333333 T=4 H=.2 v=2.5 lam=50 dt=0.02 / rule=R / rule=F / rule=M
g16	python -W ignore dyn.py crush out_f16 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=3 dt=0.12 / rule=R / rule=F / rule=M
g17	python -W ignore dyn.py crush out_f17 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=3 dt=0.06 / rule=R / rule=F / rule=M
g18	python -W ignore dyn.py crush out_f18 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=3 dt=0.02 / rule=R / rule=F / rule=M
g19	python -W ignore dyn.py crush out_f19 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=50 dt=0.12 / rule=R / rule=F / rule=M
g20	python -W ignore dyn.py crush out_f20 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=50 dt=0.06 / rule=R / rule=F / rule=M
g21	python -W ignore dyn.py crush out_f21 nq=7 rho=.333333333333333333 T=4 H=.2 v=4 lam=50 dt=0.02 / rule=R / rule=F / rule=M
g22	python -W ignore dyn.py ring out_f22 nq=7 rho=.333333333333333333 soft=1e-1 dt=1 n=60 v=.3 spin=.3 lam=5 / rule=R / rule=F / rule=M
g23	python -W ignore dyn.py ring out_f23 nq=7 rho=.333333333333333333 soft=1e-2 dt=1 n=60 v=.3 spin=.3 lam=5 / rule=R / rule=F / rule=M
g24	python -W ignore dyn.py ring out_f24 nq=7 rho=.333333333333333333 soft=1e-6 dt=1 n=60 v=.3 spin=.3 lam=5 / rule=R / rule=F / rule=M
g25	python -W ignore dyn.py ring out_f25 nq=7 rho=.333333333333333333 v=0 spin=1 dt=.1 n=40 rule=R lam=100 / soft=1e-2 / soft=1e-4 / soft=1e-6 / soft=1e-8 / soft=1e-10 / soft=0
g26	python -W ignore dyn.py turn out_f26 nq=7 rho=.333333333333333333 N=60 per=10 spin=.77 t=.1 / rule=R / rule=F / rule=M
g27	python -W ignore dyn.py turn out_f27 nq=7 rho=.333333333333333333 N=120 per=10 spin=.77 t=.1 / rule=R / rule=F / rule=M
g28	python -W ignore dyn.py turn out_f28 nq=7 rho=.333333333333333333 N=960 per=10 spin=.77 t=.1 rule=M /
g29	python -W ignore dyn.py turn out_f29 nq=7 rho=.333333333333333333 N=60 per=10 spin=.3 t=.1 / rule=R / rule=F / rule=M
g30	python -W ignore dyn.py turn out_f30 nq=7 rho=.333333333333333333 N=120 per=10 spin=.3 t=.1 / rule=R / rule=F / rule=M
g31	python -W ignore dyn.py turn out_f31 nq=7 rho=.333333333333333333 N=960 per=10 spin=.3 t=.1 rule=M /
