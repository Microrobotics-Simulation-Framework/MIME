fm6	python run.py f-m2d1e-6.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 loads=0,3 eps=1e-6 lam=L edge=1
fm7	python run.py f-m2d1e-7.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=1
fm8	python run.py f-m2d1e-8.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 loads=0,3 eps=1e-8 lam=L edge=1
fm7n	python run.py f-m2dn4.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=1
fm7o	python run.py f-m2dno.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=4 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=0
fm7r	python run.py f-m2drg.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=1 ridge=1e-11
fm0	python run.py f-m0d.json scene=m fields=chi+lay h=1 al=4e4 n=4 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=1 ; python run.py f-m1d.json scene=m fields=chi+lay0+lay1c h=1 al=4e4 n=3 sub=.5 big=16000 loads=0,3 eps=1e-7 lam=L edge=1
ft	python run.py f-t2d7.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 eps=1e-7 lam=L edge=1 ; python run.py f-t2dR3.json scene=t fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 eps=1e-7 lam=L edge=1 reach=3 loads=0,3 ; python run.py f-t3d.json scene=t fields=chi+lay0c+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 eps=1e-7 lam=L edge=1 loads=0,3
fr	python run.py f-m2r7.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 sub=.5 big=16000 eps=1e-7 lam=L edge=1 loads=0,3 ; python run.py f-m2r8.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=0 n=4 sub=.5 big=16000 eps=1e-8 lam=L edge=1 loads=0,3 ; python run.py f-q2r7.json scene=q fields=chi+lay0+lay1c+film1c h=1 al=0 n=5 sub=.5 big=16000 eps=1e-7 lam=L edge=1 loads=0,2,3
fU	python run.py f-mU2d.json scene=m fields=chi+lay0+lay1c+film1c h=1 al=4e4 n=3 sub=.5 big=16000 eps=1e-7 lam=L edge=1 tie=0 loads=0,3
