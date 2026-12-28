sheet	python run.py e-sheet1.json scene=sheet h=1 n=5 nul=1
sheet2	python run.py e-sheet2.json scene=sheet h=.66666666667 n=5 nul=1
sheetd	python run.py e-sheet1d.json scene=sheet h=1 n=3 al=4e4 nul=1
two5d	python run.py e-two005d.json scene=two h=1 n=3 al=4e4 gap=.005 nul=1
two52	python run.py e-two005h2.json scene=two h=.66666666667 n=4 gap=.005 nul=1
qg	python run.py e-qg01t.json scene=q gap=.01 h=1 n=4 turn=35 nul=1
turn2	python run.py e-turn2.json scene=t h=.66666666667 n=3 turn=35 nul=1
long2	python run.py e-long2.json scene=long h=.66666666667 n=3 nul=1
cr	python count.py e-crod1.json scene=rod h=1 n=6 ; python count.py e-crod2.json scene=rod h=.66666666667 n=4
cq	python count.py e-cqd.json scene=q h=1 n=4 al=4e4
c2	python count.py e-ctwo.json scene=two h=1 n=4 gap=.005
