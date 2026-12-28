t10	python zmove.py out/t10.json z=1.3 rho=4000 dts=.1*3 lev=8,12,16 d0=.002
t05	python zmove.py out/t05.json z=1.3 rho=4000 dts=.05*6 lev=8,12 d0=.0015
t02	python zmove.py out/t02.json z=1.3 rho=4000 dts=.025*12 lev=8,12 d0=.001
t01	python zmove.py out/t01.json z=1.3 rho=4000 dts=.0125*24 lev=6,9 d0=.0008
tdn	python zmove.py out/tdn.json z=1.3 rho=4000 dts=.05*3_.0125*5 lev=8,12 d0=.001
tup	python zmove.py out/tup.json z=1.3 rho=4000 dts=.0125*5_.05*3 lev=8,12 d0=.001
tx	python zmove.py out/tx.json z=1.42 rho=1000 dts=.01*16 lev=6,9 d0=.0015
ts4	python zmove.py out/ts4.json z=1 rho=1000 dts=.025*9 sch=1*5_0*4 v=-3.6 lev=8,12 d0=.002 && python zmove.py out/ts4b.json z=1 rho=7.5 dts=.025*9 sch=1*5_0*4 v=-3.6 lev=8,12 d0=.004
ts5	python zmove.py out/ts5.json z=1 rho=1000 dts=.025*9 sch=1*5_0*4 v=-3.84 lev=8,12 d0=.002 && python zmove.py out/ts5b.json z=1 rho=7.5 dts=.025*9 sch=1*5_0*4 v=-3.84 lev=8,12 d0=.004
ts6	python zmove.py out/ts6.json z=1 rho=1000 dts=.025*9 sch=1*5_0*4 v=-3.96 lev=8,12 d0=.002 && python zmove.py out/ts6b.json z=1 rho=7.5 dts=.025*9 sch=1*5_0*4 v=-3.96 lev=8,12 d0=.004
mthin	python mac.py out/mthin1.json half=1,.8,.1 gaps=1 k2=100000 axes=0,2 lev=8,12,16 d0=.001 && python mac.py out/mthin2.json half=1,.8,.03 gaps=1 k2=100000 axes=0,2 lev=8,12,16 d0=.001 && python mac.py out/mthin3.json half=1,.1,.1 gaps=1 k2=100000 axes=0,2 lev=8,12,16 d0=.001 && python mac.py out/mthin4.json half=1,.03,.03 gaps=1 k2=100000 axes=0,2 lev=8,12,16 d0=.001
mgap	python mac.py out/mgap.json gaps=1,.3,.2,.1,.05,.02 k2=0,40000 axes=2,0 lev=8,12,16 d0=.002
bi	python bspin.py out/bi7.json 7 7 10 30 && python bspin.py out/bi9.json 7 9 10 30
