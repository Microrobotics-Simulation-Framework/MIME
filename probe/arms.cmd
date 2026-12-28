A	python march.py h-A.npz straight-dense-b nst=15
C	python march.py h-C.npz straight-dense-b nst=15 carry=2 stops=d iters=0
B	python march.py h-B.npz straight-dense-b nst=15 fields=chi+film+lay stops=d iters=0
O1	python run.py h-Ot1.json scene=O0 n=5 sub=.5 steps=0 ; python run.py h-Ot1d.json scene=O0 al=1e4 n=5 sub=.5 steps=0
O2	python run.py h-Ot2.json scene=O0 h=.66666666667 n=5 sub=.5 steps=0 big=22000
Ou	python run.py h-Ou1.json scene=O0 n=5 sub=.5 steps=0 tie=0 ; python run.py h-Ou1d.json scene=O0 al=1e4 n=5 sub=.5 steps=0 tie=0 ; python run.py h-Ou2.json scene=O0 h=.66666666667 n=5 sub=.5 steps=0 tie=0 big=9000
Os	python run.py h-Os1.json scene=O n=5 sub=.5 loads=0,3
