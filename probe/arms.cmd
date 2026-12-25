o_h1_H05_d02_C	python cases.py o_h1_H05_d02_C.json S6d.soft0.3 --set dt=.02,H=.5,pt=0,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H05_d02_P	python cases.py o_h1_H05_d02_P.json S6d.soft0.3 --set dt=.02,H=.5,pt=1,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H1_d02_P	python cases.py o_h1_H1_d02_P.json S6d.soft0.3 --set dt=.02,H=1,pt=1,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H05r0125_d02_P	python cases.py o_h1_H05r0125_d02_P.json S6d.soft0.3 --set dt=.02,H=.5,Hr=.125,pt=1,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H05_d02_V	python cases.py o_h1_H05_d02_V.json S6d.soft0.3 --set dt=.02,H=.5,pt=2,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H1_d02_V	python cases.py o_h1_H1_d02_V.json S6d.soft0.3 --set dt=.02,H=1,pt=2,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
o_h1_H05r0125_d02_V	python cases.py o_h1_H05r0125_d02_V.json S6d.soft0.3 --set dt=.02,H=.5,Hr=.125,pt=2,mu=.05,k0=0,own=1,threads=1,log=20,budget=3400
ow3_h1_H05_d02_P	python cases.py ow3_h1_H05_d02_P.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1 --pose 0 --set dt=.02,H=.5,budget=3000,pt=1,threads=1,log=20,snap=.2,own=1
ow3_h1_H05_d02_V	python cases.py ow3_h1_H05_d02_V.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1 --pose 0 --set dt=.02,H=.5,budget=3000,pt=2,threads=1,log=20,snap=.2,own=1
