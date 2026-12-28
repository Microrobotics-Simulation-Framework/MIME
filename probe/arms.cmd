c0	python run.py m0pt25.json scene=m fields=chi+lay al=0 sub=.5 n=5 steps=0 ; python run.py m0pt26.json scene=m fields=chi+lay al=0 sub=.5 n=6 steps=0 ; python run.py m0pt34.json scene=m fields=chi+lay al=0 sub=.33333333333 n=4 steps=0
c1	python run.py m1pt25.json scene=m fields=chi+lay0+lay1c al=0 sub=.5 n=5 steps=0 ; python run.py m1pt26.json scene=m fields=chi+lay0+lay1c al=0 sub=.5 n=6 steps=0 ; python run.py m1pt34.json scene=m fields=chi+lay0+lay1c al=0 sub=.33333333333 n=4 steps=0
c2	python run.py m2pt25.json scene=m fields=chi+lay0+lay1c+film1c al=0 sub=.5 n=5 steps=0 ; python run.py m2pt26.json scene=m fields=chi+lay0+lay1c+film1c al=0 sub=.5 n=6 steps=0 ; python run.py m2pt34.json scene=m fields=chi+lay0+lay1c+film1c al=0 sub=.33333333333 n=4 steps=0
cd24	python run.py m2dpt24.json scene=m fields=chi+lay0+lay1c+film1c al=4e4 sub=.5 n=4 steps=0 direct=1 big=16000
cd25	python run.py m2dpt25.json scene=m fields=chi+lay0+lay1c+film1c al=4e4 sub=.5 n=5 steps=0 direct=1 big=16000
