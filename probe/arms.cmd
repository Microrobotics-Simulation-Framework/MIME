w1a	python fre.py w1a.json rule=A body=box half=.75,.5 dt=.001 n=180 every=10
w1b	python fre.py w1b.json rule=A body=box half=.75,.5 dt=.0003 n=600 every=10
w2b4	python fre.py w2b4.json rule=C body=box half=.75,.5 dt=.1 n=12 sub=4
w2b8	python fre.py w2b8.json rule=C body=box half=.75,.5 dt=.1 n=12 sub=8
w2p4	python fre.py w2p4.json rule=C body=plate half=.8,.05 dt=.1 n=12 sub=4
w3	python fre.py w3.json rule=C body=plate half=.8,.05 dt=.03 n=300 U=0,0,2.4 nq=8 every=5
w4a	python fre.py w4a.json rule=C body=box half=.75,.5 dt=.03 n=20 spec=1e2
w4b	python fre.py w4b.json rule=C body=box half=.75,.5 dt=.03 n=20 spec=1e6
w5	python fre.py w5.json rule=C body=box half=.75,.5 dt=.03 n=20 h=.5 lm=.03
w5a	python fre.py w5a.json rule=A body=box half=.75,.5 dt=.03 n=20 h=.5 lm=.03
