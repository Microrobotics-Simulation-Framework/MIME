spin_h05_H025_d02_P	python cases.py spin_h05_H025_d02_P.json T:V=.5:W=.2:Om=2:E=0 --set dt=.02,H=.25,h=.5,pt=1,threads=1,log=20,budget=3400
spin_h05_H025_d02_V	python cases.py spin_h05_H025_d02_V.json T:V=.5:W=.2:Om=2:E=0 --set dt=.02,H=.25,h=.5,pt=2,threads=1,log=20,budget=3400
gasl_h05_H025_d02_P	python cases.py gasl_h05_H025_d02_P.json T:G=.5:lam=20:rho=.5 --set dt=.02,H=.25,h=.5,pt=1,threads=1,log=20,budget=3400
gasl_h05_H025_d02_V	python cases.py gasl_h05_H025_d02_V.json T:G=.5:lam=20:rho=.5 --set dt=.02,H=.25,h=.5,pt=2,threads=1,log=20,budget=3400
por2_h05_H025_d02_P	python cases.py por2_h05_H025_d02_P.json T:nu=0:G=5:rho=2 --set dt=.02,H=.25,h=.5,pt=1,threads=1,log=20,budget=3400
por2_h05_H025_d02_V	python cases.py por2_h05_H025_d02_V.json T:nu=0:G=5:rho=2 --set dt=.02,H=.25,h=.5,pt=2,threads=1,log=20,budget=3400
porh_h05_H025_d02_P	python cases.py porh_h05_H025_d02_P.json T:nu=0:G=5:rho=.5 --set dt=.02,H=.25,h=.5,pt=1,threads=1,log=20,budget=3400
porh_h05_H025_d02_V	python cases.py porh_h05_H025_d02_V.json T:nu=0:G=5:rho=.5 --set dt=.02,H=.25,h=.5,pt=2,threads=1,log=20,budget=3400
