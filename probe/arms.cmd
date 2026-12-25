l_h1_H1_d02_C	python cases.py l_h1_H1_d02_C.json S6d.soft0.3 --set dt=.02,H=1,pt=0,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d02_C	python cases.py l_h1_H05_d02_C.json S6d.soft0.3 --set dt=.02,H=.5,pt=0,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H025_d02_C	python cases.py l_h1_H025_d02_C.json S6d.soft0.3 --set dt=.02,H=.25,pt=0,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d04_C	python cases.py l_h1_H05_d04_C.json S6d.soft0.3 --set dt=.04,H=.5,pt=0,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d01_C	python cases.py l_h1_H05_d01_C.json S6d.soft0.3 --set dt=.01,H=.5,pt=0,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h2_H1_d02_C	python cases.py l_h2_H1_d02_C.json S6d.soft0.3 --set dt=.02,H=1,h=2,pt=0,budget=1500,mu=.05,threads=1,log=20,k0=0 && python cases.py l_h2_H05_d02_C.json S6d.soft0.3 --set dt=.02,H=.5,h=2,pt=0,budget=1500,mu=.05,threads=1,log=20,k0=0
l_h1_H1_d02_P	python cases.py l_h1_H1_d02_P.json S6d.soft0.3 --set dt=.02,H=1,pt=1,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d02_P	python cases.py l_h1_H05_d02_P.json S6d.soft0.3 --set dt=.02,H=.5,pt=1,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H025_d02_P	python cases.py l_h1_H025_d02_P.json S6d.soft0.3 --set dt=.02,H=.25,pt=1,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d04_P	python cases.py l_h1_H05_d04_P.json S6d.soft0.3 --set dt=.04,H=.5,pt=1,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d01_P	python cases.py l_h1_H05_d01_P.json S6d.soft0.3 --set dt=.01,H=.5,pt=1,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h2_H1_d02_P	python cases.py l_h2_H1_d02_P.json S6d.soft0.3 --set dt=.02,H=1,h=2,pt=1,budget=1500,mu=.05,threads=1,log=20,k0=0 && python cases.py l_h2_H05_d02_P.json S6d.soft0.3 --set dt=.02,H=.5,h=2,pt=1,budget=1500,mu=.05,threads=1,log=20,k0=0
l_h1_H0125_d02_P	python cases.py l_h1_H0125_d02_P.json S6d.soft0.3 --set dt=.02,H=.125,pt=1,steps=70,budget=3400,mu=.05,threads=1,log=20,k0=0
l_h05_H025_d02_P	python cases.py l_h05_H025_d02_P.json S6d.soft0.3 --set dt=.02,H=.25,h=.5,pt=1,steps=70,budget=3400,mu=.05,threads=1,log=20,k0=0
l_h1_H1_d02_V	python cases.py l_h1_H1_d02_V.json S6d.soft0.3 --set dt=.02,H=1,pt=2,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d02_V	python cases.py l_h1_H05_d02_V.json S6d.soft0.3 --set dt=.02,H=.5,pt=2,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H025_d02_V	python cases.py l_h1_H025_d02_V.json S6d.soft0.3 --set dt=.02,H=.25,pt=2,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d04_V	python cases.py l_h1_H05_d04_V.json S6d.soft0.3 --set dt=.04,H=.5,pt=2,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h1_H05_d01_V	python cases.py l_h1_H05_d01_V.json S6d.soft0.3 --set dt=.01,H=.5,pt=2,budget=3300,mu=.05,threads=1,log=20,k0=0
l_h2_H1_d02_V	python cases.py l_h2_H1_d02_V.json S6d.soft0.3 --set dt=.02,H=1,h=2,pt=2,budget=1500,mu=.05,threads=1,log=20,k0=0 && python cases.py l_h2_H05_d02_V.json S6d.soft0.3 --set dt=.02,H=.5,h=2,pt=2,budget=1500,mu=.05,threads=1,log=20,k0=0
l_h1_H0125_d02_V	python cases.py l_h1_H0125_d02_V.json S6d.soft0.3 --set dt=.02,H=.125,pt=2,steps=70,budget=3400,mu=.05,threads=1,log=20,k0=0
l_h05_H025_d02_V	python cases.py l_h05_H025_d02_V.json S6d.soft0.3 --set dt=.02,H=.25,h=.5,pt=2,steps=70,budget=3400,mu=.05,threads=1,log=20,k0=0
k1_check	python cases.py k1_a_h1_H05_d04_P.json S6d.soft0.3 --set dt=.04,H=.5,pt=1,threads=1,log=20,budget=1500,k0=1 && python cases.py k0_a_h1_H05_d04_P.json S6d.soft0.3 --set dt=.04,H=.5,pt=1,threads=1,log=20,budget=1500,k0=0
