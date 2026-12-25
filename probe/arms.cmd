a	python run.py ch8T chain 8 1e-2 T,Th,W 0.01,0.03,0.1,0.2,0.5
b	python run.py ch8U chain 8 1e-2 U,Xf 0.01,0.03,0.1,0.2,0.5
c	NQ=7 python run.py ch16T chain 16 1e-2 T,W 0.03,0.1,0.2
d	python run.py kl8U kicklat 8 0.3 U 701 && python run.py kl8T kicklat 8 0.3 T 701 && python run.py kl8Xf kicklat 8 0.3 Xf 701
e	python run.py kl8T2 kicklat 8 1e-2 T 702 && python run.py kl8Xf2 kicklat 8 1e-2 Xf 702
f	python beta.py Uw,T,Xf 1e-2 0.2 lat && python beta.py Uw,U,T,Wh 1e-3 0.61 tip
