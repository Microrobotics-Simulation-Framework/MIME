k5	python run.py k-q2h4n5.json scene=q fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=5 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3
k6	python run.py k-q2h4n6.json scene=q fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=6 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3
kg	python run.py k-q2h4g.json scene=q fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=4 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3 gr=.5/.125
kt	python run.py k-t2h4n5.json scene=t fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=5 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3
k0	python run.py k-q0h4.json scene=q fields=chi+lay h=.33333333333 al=0 n=4 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3 ; python run.py k-q1h4.json scene=q fields=chi+lay0+lay1c h=.33333333333 al=0 n=4 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3
ke	python run.py k-q2h4e6.json scene=q fields=chi+lay0+lay1c+film1c h=.33333333333 al=0 n=4 sub=.5 eps=1e-7 lam=L edge=1 direct=cg loads=0,3 eps=1e-6
