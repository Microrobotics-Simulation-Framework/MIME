gm_P_H025	python cases.py gm_P_H025.json S6d.soft0.3 --set dt=.02,H=.25,pt=1,budget=3300,mu=.5,threads=1,log=20,k0=0
gm_P_H05	python cases.py gm_P_H05.json S6d.soft0.3 --set dt=.02,H=.5,pt=1,budget=3300,mu=.5,threads=1,log=20,k0=0
gm_C_H05	python cases.py gm_C_H05.json S6d.soft0.3 --set dt=.02,H=.5,budget=3300,mu=.5,threads=1,log=20 --pose 0
gm_C_H1	python cases.py gm_C_H1.json S6d.soft0.3 --set dt=.02,H=1,budget=3300,mu=.5,threads=1,log=20 --pose 0
