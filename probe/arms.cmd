eb2	python cases.py eb2.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.5,log=10,threads=4,budget=3000
eq2	python cases.py eq2.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.5,log=10,threads=4,budget=3000,ctl=sq
em2	python cases.py em2.json S6d.soft0.4999 --pose 0 --set dt=.02,H=.5,log=10,threads=4,budget=3000,ctl=mat
eo_b	python cases.py eo_b.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.5,log=10,threads=4,budget=3000,group=0
eo_m	python cases.py eo_m.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.5,log=10,threads=4,budget=3000,group=0,ctl=mat
