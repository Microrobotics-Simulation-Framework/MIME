a_h05_H025_d04_C	python cases.py a_h05_H025_d04_C.json S6d.soft0.3 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,threads=1,log=20
a_h05_H025_d04_P	python cases.py a_h05_H025_d04_P.json S6d.soft0.3 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,pt=1,threads=1,log=20
a_h05_H025_d04_V	python cases.py a_h05_H025_d04_V.json S6d.soft0.3 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,pt=2,threads=1,log=20
a_h05_H025_d02_C	python cases.py a_h05_H025_d02_C.json S6d.soft0.3 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,threads=1,log=20
a_h05_H025_d02_P	python cases.py a_h05_H025_d02_P.json S6d.soft0.3 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,pt=1,threads=1,log=20
a_h05_H025_d02_V	python cases.py a_h05_H025_d02_V.json S6d.soft0.3 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,pt=2,threads=1,log=20
a_ref_d01_P	python cases.py a_ref_d01_P.json S6d.soft0.3 --pose 0 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,pt=1,threads=1,log=20
a_ref_d01_V	python cases.py a_ref_d01_V.json S6d.soft0.3 --pose 0 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,pt=2,threads=1,log=20
a_ref_d01_Q	python cases.py a_ref_d01_Q.json S6d.soft0.3 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,threads=1,log=20,ctl=sq
e_h05_H025_d04_C	python cases.py e_h05_H025_d04_C.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,threads=1,log=20
e_h05_H025_d04_P	python cases.py e_h05_H025_d04_P.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,pt=1,threads=1,log=20
e_h05_H025_d04_V	python cases.py e_h05_H025_d04_V.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.25,h=.5,budget=3300,pt=2,threads=1,log=20
e_h05_H025_d02_C	python cases.py e_h05_H025_d02_C.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,threads=1,log=20
e_h05_H025_d02_P	python cases.py e_h05_H025_d02_P.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,pt=1,threads=1,log=20
e_h05_H025_d02_V	python cases.py e_h05_H025_d02_V.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=3400,pt=2,threads=1,log=20
e_ref_d01_P	python cases.py e_ref_d01_P.json S6d.soft0.4999 --pose 0 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,pt=1,threads=1,log=20
e_ref_d01_V	python cases.py e_ref_d01_V.json S6d.soft0.4999 --pose 0 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,pt=2,threads=1,log=20
e_ref_d01_Q	python cases.py e_ref_d01_Q.json S6d.soft0.4999 --set dt=.01,H=.25,h=.5,steps=100,budget=3400,threads=1,log=20,ctl=sq
w3_h05_H025_d02_	python cases.py w3_h05_H025_d02_C.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,threads=1,log=20,snap=.2 && python cases.py w3_h05_H025_d02_P.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,pt=1,threads=1,log=20,snap=.2 && python cases.py w3_h05_H025_d02_V.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,pt=2,threads=1,log=20,snap=.2
w5_h05_H025_d02_	python cases.py w5_h05_H025_d02_C.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1:nu=.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,threads=1,log=20,snap=.2 && python cases.py w5_h05_H025_d02_P.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1:nu=.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,pt=1,threads=1,log=20,snap=.2 && python cases.py w5_h05_H025_d02_V.json T:wall=.6:V=1:W=-3:Om=0:E=0:T=1:nu=.4999 --pose 0 --set dt=.02,H=.25,h=.5,budget=1100,pt=2,threads=1,log=20,snap=.2
