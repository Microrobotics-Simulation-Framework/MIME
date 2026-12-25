a	python run.py ch8T chain 8 1e-2 T,W 0.01,0.03,0.1,0.2,0.5
a2	python run.py ch8Th chain 8 1e-2 Th 0.01,0.03,0.1,0.2,0.5
b	python run.py ch8U chain 8 1e-2 U,Xf 0.01,0.03,0.1,0.2,0.5
c	NQ=7 python run.py ch16T chain 16 1e-2 T,W 0.03,0.1,0.2
f	python beta.py Uw,T,Xf 1e-2 0.2 lat && python beta.py Uw,U,T,Wh 1e-3 0.61 tip
