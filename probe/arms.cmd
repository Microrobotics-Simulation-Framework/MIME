c_k2	python cases.py c_k2.json S6g --pose 0 --set dt=.04,K_max=2,H=.5,log=5,threads=4,budget=3000
c_k2d	python cases.py c_k2d.json S6g --pose 0 --set dt=.02,K_max=2,H=.5,log=5,threads=4,budget=3000
c_k2p1	python cases.py c_k2p1.json S6g --pose 1 --set dt=.04,K_max=2,H=.5,log=5,threads=4,budget=3000
c_k2H	python cases.py c_k2H.json S6g --pose 0 --set dt=.04,K_max=2,H=.25,log=5,threads=4,budget=3000
c_own	python cases.py c_own.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.5,group=0,log=5,threads=4,budget=3000
c_ownH	python cases.py c_ownH.json S6d.soft0.4999 --pose 0 --set dt=.04,H=.25,group=0,log=5,threads=4,budget=3000
