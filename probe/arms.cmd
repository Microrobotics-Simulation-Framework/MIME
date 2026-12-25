fd1	python run.py fd seed=1 count=4 name=fd1
fd2	python run.py fd seed=2 count=4 name=fd2
fd3	python run.py fd seed=3 count=4 name=fd3
fd4	python run.py fd seed=4 count=4 name=fd4
fd5	python run.py fd seed=5 count=4 name=fd5
fd6	python run.py fd seed=6 count=4 name=fd6
fdn12	python run.py fd seed=1 count=4 n=12 name=fdn12
fdn16	python run.py fd seed=1 count=2 n=16 name=fdn16
ev1	python run.py ev seed=1 count=4 name=ev1
ev2	python run.py ev seed=2 count=4 name=ev2
ev3	python run.py ev seed=3 count=4 name=ev3
ev4	python run.py ev seed=4 count=4 name=ev4
ev5	python run.py ev seed=5 count=4 name=ev5
ev6	python run.py ev seed=6 count=4 name=ev6
evh1	python run.py ev seed=1 count=2 h=0.5 name=evh1
evn1	python run.py ev seed=1 count=4 n=14 name=evn1
evh2	python run.py ev seed=2 count=2 h=0.5 name=evh2
evn2	python run.py ev seed=2 count=4 n=14 name=evn2
evh3	python run.py ev seed=3 count=2 h=0.5 name=evh3
evn3	python run.py ev seed=3 count=4 n=14 name=evn3
opt1	python run.py opt seed=1 count=20 name=opt1
opt2	python run.py opt seed=2 count=20 name=opt2
opt3	python run.py opt seed=3 count=20 name=opt3
opt4	python run.py opt seed=4 count=20 name=opt4
opt5	python run.py opt seed=5 count=20 name=opt5
opt6	python run.py opt seed=6 count=20 name=opt6
opt7	python run.py opt seed=7 count=20 name=opt7
opt8	python run.py opt seed=8 count=20 name=opt8
opt9	python run.py opt seed=9 count=20 name=opt9
opt10	python run.py opt seed=10 count=20 name=opt10
near01	python run.py opt seed=101 near=0.03 count=20 name=near01
near02	python run.py opt seed=102 near=0.03 count=20 name=near02
near11	python run.py opt seed=111 near=0.1 count=20 name=near11
near12	python run.py opt seed=112 near=0.1 count=20 name=near12
near21	python run.py opt seed=121 near=0.3 count=20 name=near21
near22	python run.py opt seed=122 near=0.3 count=20 name=near22
bf1	python run.py bfgs seed=1 count=4 name=bf1
bf2	python run.py bfgs seed=2 count=4 name=bf2
bf3	python run.py bfgs seed=3 count=4 name=bf3
bf4	python run.py bfgs seed=4 count=4 name=bf4
bf5	python run.py bfgs seed=5 count=4 name=bf5
m5	python run.py mot N=5 ck=2 name=m5
m20X	python run.py mot N=20 names=X es=1e-3,1e-4,1e-5,1e-6 ck=5 name=m20X
m50X	python run.py mot N=50 names=X es=1e-4,1e-5,1e-6 ck=7 name=m50X
m20Y	python run.py mot N=20 names=Y es=1e-3,1e-4,1e-5,1e-6  name=m20Y
m50Y	python run.py mot N=50 names=Y es=1e-4,1e-5,1e-6  name=m50Y
m20a	python run.py mot N=20 names=a es=1e-3,1e-4,1e-5,1e-6  name=m20a
m50a	python run.py mot N=50 names=a es=1e-4,1e-5,1e-6  name=m50a
m20mu	python run.py mot N=20 names=mu es=1e-3,1e-4,1e-5,1e-6  name=m20mu
m50mu	python run.py mot N=50 names=mu es=1e-4,1e-5,1e-6  name=m50mu
m20rho	python run.py mot N=20 names=rho es=1e-3,1e-4,1e-5,1e-6  name=m20rho
m50rho	python run.py mot N=50 names=rho es=1e-4,1e-5,1e-6  name=m50rho
m20FX	python run.py mot N=20 names=FX es=1e-3,1e-4,1e-5,1e-6  name=m20FX
m50FX	python run.py mot N=50 names=FX es=1e-4,1e-5,1e-6  name=m50FX
m20FT	python run.py mot N=20 names=FT es=1e-3,1e-4,1e-5,1e-6  name=m20FT
m50FT	python run.py mot N=50 names=FT es=1e-4,1e-5,1e-6  name=m50FT
m20q	python run.py mot N=20 dt=0.05 rho=0 names=X,Y,a,mu es=1e-3,1e-4,1e-5 name=m20q
m50q	python run.py mot N=50 dt=0.02 rho=0 names=X,Y es=1e-4,1e-5 name=m50q
