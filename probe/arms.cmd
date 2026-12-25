s01	python -W ignore bend.py out_s01 T3,E3,T6,T6p,T7,Q9d 1 1,2,4 .01,.3 lam=1.5
s02	python -W ignore bend.py out_s02 T3,E3,T6,T6p,T7,Q9d 1 1,2,4 .01,.3 lam=1e3
s03	python -W ignore bend.py out_s03 T3,E3,T6,T6p,T7,Q9d 1 1,2,4 .01,.3 lam=1e5
s04	python -W ignore bend.py out_s04 T3,E3,T6,T6p,T7,Q9d .5 1,2,4 .01,1 lam=1.5
s05	python -W ignore bend.py out_s05 T3,E3,T6,T6p,T7,Q9d .5 1,2,4 .01,1 lam=1e3
s06	python -W ignore bend.py out_s06 T3,E3,T6,T6p,T7,Q9d .5 1,2,4 .01,1 lam=1e5
s07	python -W ignore bend.py out_s07 T3,E3,T6,T6p,T7,Q9d .2 1,2,4 .01,3 lam=1.5
s08	python -W ignore bend.py out_s08 T3,E3,T6,T6p,T7,Q9d .2 1,2,4 .01,3 lam=1e3
s09	python -W ignore bend.py out_s09 T3,E3,T6,T6p,T7,Q9d .2 1,2,4 .01,3 lam=1e5
s10	python -W ignore bend.py out_s10 T3,E3,T6,T6p,T7,Q9d .1 1,2,4 .01,3 lam=1.5
s11	python -W ignore bend.py out_s11 T3,E3,T6,T6p,T7,Q9d .1 1,2,4 .01,3 lam=1e3
s12	python -W ignore bend.py out_s12 T3,E3,T6,T6p,T7,Q9d .1 1,2,4 .01,3 lam=1e5
s13	python -W ignore bend.py out_s13 T3,E3,T6,T6p,T7,Q9d .05 1,2,4 .01,3 lam=1.5
s14	python -W ignore bend.py out_s14 T3,E3,T6,T6p,T7,Q9d .05 1,2,4 .01,3 lam=1e3
s15	python -W ignore bend.py out_s15 T3,E3,T6,T6p,T7,Q9d .05 1,2,4 .01,3 lam=1e5
s16	python -W ignore bend.py out_s16 T3,E3,T6,T6p,T7,Q9d .02 1,2,4 .01,3 lam=1.5
s17	python -W ignore bend.py out_s17 T3,E3,T6,T6p,T7,Q9d .02 1,2,4 .01,3 lam=1e3
s18	python -W ignore bend.py out_s18 T3,E3,T6,T6p,T7,Q9d .02 1,2,4 .01,3 lam=1e5
s19	python -W ignore bend.py out_s19 T3,T6p,T7,Q9d .2 1,2,4 .01,3 lam=1.5 asp=4
s20	python -W ignore bend.py out_s20 T3,T6p,T7,Q9d .2 1,2,4 .01,3 lam=1e5 asp=4
s21	python -W ignore bend.py out_s21 T3,T6p,T7,Q9d .05 1,2,4 .01,3 lam=1.5 asp=4
s22	python -W ignore bend.py out_s22 T3,T6p,T7,Q9d .05 1,2,4 .01,3 lam=1e5 asp=4
s23	python -W ignore bend.py out_s23 T3,T6p,T7,Q9d .02 1,2,4 .01,3 lam=1.5 asp=4
s24	python -W ignore bend.py out_s24 T3,T6p,T7,Q9d .02 1,2,4 .01,3 lam=1e5 asp=4
s25	python -W ignore bend.py out_s25 T3,T6p,T7 .2 1,2,4 .01,3 lam=1.5 jit=.25
s26	python -W ignore bend.py out_s26 T3,T6p,T7 .2 1,2,4 .01,3 lam=1e5 jit=.25
s27	python -W ignore bend.py out_s27 T3,T6p,T7 .05 1,2,4 .01,3 lam=1.5 jit=.25
s28	python -W ignore bend.py out_s28 T3,T6p,T7 .05 1,2,4 .01,3 lam=1e5 jit=.25
s29	python -W ignore bend.py out_s29 T3,T6p,T7 .02 1,2,4 .01,3 lam=1.5 jit=.25
s30	python -W ignore bend.py out_s30 T3,T6p,T7 .02 1,2,4 .01,3 lam=1e5 jit=.25
d01	python -W ignore dyn.py swing out_d01 N=23 per=6 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d02	python -W ignore dyn.py swing out_d02 N=46 per=6 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d03	python -W ignore dyn.py swing out_d03 N=93 per=6 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d04	python -W ignore dyn.py swing out_d04 N=46 per=6 t=.1 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d05	python -W ignore dyn.py swing out_d05 N=46 per=6 t=.05 / rule=F / rule=R rho=.3
d06	python -W ignore dyn.py swing out_d06 N=46 per=6 lam=1e4 / rule=M / rule=F / rule=R rho=.3
d07	python -W ignore dyn.py swing out_d07 N=46 per=3 rule=R / kind=T3 ny=1 / kind=T3 ny=2 / kind=T3 ny=4 / kind=T7 ny=1 / kind=T7 ny=2 / kind=T7 ny=4 / kind=Q9d ny=1 / kind=Q9d ny=2 / kind=Q9d ny=4
d08	python -W ignore dyn.py ring out_d08 soft=1e-1 dt=1 n=60 v=.5 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d09	python -W ignore dyn.py ring out_d09 soft=1e-2 dt=1 n=60 v=.5 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d10	python -W ignore dyn.py ring out_d10 soft=1e-3 dt=1 n=60 v=.5 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d11	python -W ignore dyn.py ring out_d11 soft=1e-5 dt=1 n=60 v=.5 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d12	python -W ignore dyn.py ring out_d12 soft=1e-8 dt=1 n=60 v=.5 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / rule=Rs rho=0
d13	python -W ignore dyn.py crush out_d13 T=4 v=1.5 dt=0.2 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d14	python -W ignore dyn.py crush out_d14 T=4 v=1.5 dt=0.1 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d15	python -W ignore dyn.py crush out_d15 T=4 v=1.5 dt=0.05 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d16	python -W ignore dyn.py crush out_d16 T=4 v=1.5 dt=0.025 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d17	python -W ignore dyn.py crush out_d17 T=4 v=1.5 dt=.004 rule=M /  / rule=R rho=.5
d18	python -W ignore dyn.py crush out_d18 T=4 v=3 dt=0.2 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d19	python -W ignore dyn.py crush out_d19 T=4 v=3 dt=0.1 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d20	python -W ignore dyn.py crush out_d20 T=4 v=3 dt=0.05 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d21	python -W ignore dyn.py crush out_d21 T=4 v=3 dt=0.025 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d22	python -W ignore dyn.py crush out_d22 T=4 v=3 dt=.004 rule=M /  / rule=R rho=.5
d23	python -W ignore dyn.py crush out_d23 T=4 v=6 dt=0.2 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d24	python -W ignore dyn.py crush out_d24 T=4 v=6 dt=0.1 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d25	python -W ignore dyn.py crush out_d25 T=4 v=6 dt=0.05 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d26	python -W ignore dyn.py crush out_d26 T=4 v=6 dt=0.025 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5 / kind=T3 rule=F H=.125 / kind=T3 rule=R rho=.3 H=.125
d27	python -W ignore dyn.py crush out_d27 T=4 v=6 dt=.004 rule=M /  / rule=R rho=.5
d28	python -W ignore dyn.py crush out_d28 T=4 v=1.5 dt=.1 lam=100 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d29	python -W ignore dyn.py crush out_d29 T=4 v=1.5 dt=.1 kind=T6p / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d30	python -W ignore dyn.py crush out_d30 T=4 v=4 dt=.1 lam=100 / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d31	python -W ignore dyn.py crush out_d31 T=4 v=4 dt=.1 kind=T6p / rule=M / rule=F / rule=E / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d32	python -W ignore dyn.py turn out_d32 N=60 per=10 spin=.77 amp=.02 / rule=M / rule=F / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d33	python -W ignore dyn.py turn out_d33 N=120 per=10 spin=.77 amp=.02 / rule=M / rule=F / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d34	python -W ignore dyn.py turn out_d34 N=240 per=10 spin=.77 amp=.02 / rule=M / rule=F / rule=R rho=0 / rule=R rho=.3 / rule=R rho=.5
d35	python -W ignore dyn.py turn out_d35 N=1920 per=10 spin=.77 amp=.02 / rule=M
d36	python -W ignore dyn.py ring out_d36 v=0 spin=1 dt=.1 n=40 rule=R rho=.3 / soft=1 / soft=1e-1 / soft=1e-2 / soft=1e-4 / soft=1e-6 / soft=1e-8 / soft=1e-10 / soft=1e-12 / soft=0
d37	python -W ignore dyn.py ring out_d37 v=0 spin=1 dt=.1 n=40 rule=R rho=0 / soft=1 / soft=1e-1 / soft=1e-2 / soft=1e-4 / soft=1e-6 / soft=1e-8 / soft=1e-10 / soft=1e-12 / soft=0
d38	python -W ignore dyn.py ring out_d38 v=0 spin=1 dt=.1 n=40 rule=F / soft=1 / soft=1e-1 / soft=1e-2 / soft=1e-4 / soft=1e-6 / soft=1e-8 / soft=1e-10 / soft=1e-12 / soft=0
