q83	python run.py q-3-8.json N=8 n=3 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q85	python run.py q-5-8.json N=8 n=5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q86	python run.py q-6-8.json N=8 n=6 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q123	python run.py q-3-12.json N=12 n=3 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q125	python run.py q-5-12.json N=12 n=5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q126	python run.py q-6-12.json N=12 n=6 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q163	python run.py q-3-16.json N=16 n=3 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q165	python run.py q-5-16.json N=16 n=5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=0
q204	python run.py q-4-20.json N=20 n=4 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=1
q205	python run.py q-5-20.json N=20 n=5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 f4=1
qt26	python run.py q-t26-5s1-8.json N=8 pose=t26 n=5 sub=1 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 ; python run.py q-t26-6s1-8.json N=8 pose=t26 n=6 sub=1 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 ; python run.py q-t26-4s0.5-8.json N=8 pose=t26 n=4 sub=0.5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5
qgen	python run.py q-gen-5s1-8.json N=8 pose=gen n=5 sub=1 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 ; python run.py q-gen-6s1-8.json N=8 pose=gen n=6 sub=1 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5 ; python run.py q-gen-4s0.5-8.json N=8 pose=gen n=4 sub=0.5 grade=.1/.3 scene=plate fields=chi+film stride=2 loads=0,5
qc4	python run.py qc-4-8.json N=8 n=4 grade=.1/.3 scene=cube fields=chi+film stride=2 loads=0,5 ; python run.py qc-4-12.json N=12 n=4 grade=.1/.3 scene=cube fields=chi+film stride=2 loads=0,5
qc5	python run.py qc-5-8.json N=8 n=5 grade=.1/.3 scene=cube fields=chi+film stride=2 loads=0,5 ; python run.py qc-5-12.json N=12 n=5 grade=.1/.3 scene=cube fields=chi+film stride=2 loads=0,5
qd4	python run.py qd-4-8.json N=8 n=4 scene=plate fields=chi+lay1 grade=.01/.03/.08/.2 rho=1e4 stride=2 loads=0,2,5
qd5	python run.py qd-5-8.json N=8 n=5 scene=plate fields=chi+lay1 grade=.01/.03/.08/.2 rho=1e4 stride=2 loads=0,2,5
