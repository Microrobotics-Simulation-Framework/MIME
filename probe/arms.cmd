r	python run.py q-O0r.json scene=O0 n=5 sub=.5 f4=0 ; python run.py q-Or.json scene=O n=5 sub=.5 f4=0 ; python run.py q-O2r.json scene=O2 n=5 sub=.5 f4=0
d	python run.py q-Od.json scene=O al=1e4 n=5 sub=.5 f4=0 ; python run.py q-O2d.json scene=O2 al=1e4 n=5 sub=.5 f4=0
r2	python run.py q-Or2.json scene=O h=.66666666667 n=5 sub=.5 f4=0 big=9000 direct=cg loads=0,3
U	python run.py q-Uor.json scene=O tie=0 n=5 sub=.5 f4=0 loads=0,3 ; python run.py q-Uod.json scene=O al=1e4 tie=0 n=5 sub=.5 f4=0 loads=0,3
