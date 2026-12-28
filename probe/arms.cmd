r	python run.py j-O0r.json scene=O0 n=5 sub=.5 ; python run.py j-Or.json scene=O n=5 sub=.5 ; python run.py j-O2r.json scene=O2 n=5 sub=.5
d	python run.py j-Od.json scene=O al=1e4 n=5 sub=.5 ; python run.py j-O2d.json scene=O2 al=1e4 n=5 sub=.5
r2	python run.py j-Or2.json scene=O h=.66666666667 n=5 sub=.5 big=9000 direct=cg loads=0,3
U	python run.py j-Uor.json scene=O tie=0 n=5 sub=.5 loads=0,3 ; python run.py j-Uod.json scene=O al=1e4 tie=0 n=5 sub=.5 loads=0,3
