sf1	python sub.py out.json blur=.1 spread=.01
sf2	python sub.py out.json blur=.1 spread=.001
sf3	python sub.py out.json blur=.1 spread=.001 hc=.125 dt=.05
sm1	python sub.py out.json blur=.1 spread=.01 rule=middle
sm2	python sub.py out.json blur=.1 spread=.001 rule=middle
sm3	python sub.py out.json blur=.1 spread=.001 hc=.125 dt=.05 rule=middle
sz	python sub.py out.json blur=.1 spread=.01 rho=0
sz6	python sub.py out.json blur=.1 spread=.01 rho=1e-6
ml1	python flow2.py out.json scene=lea dt=.1 && cp out.json out1.json && python flow2.py out.json scene=lea dt=.05
ml2	python flow2.py out.json scene=lea dt=.05 rho=1000
ms1	python flow2.py out.json scene=str dt=.05
ms2	python flow2.py out.json scene=str dt=.05 rho=1000
mu1	python flow2.py out.json scene=sud dt=.05
mu2	python flow2.py out.json scene=sud dt=.05 rho=1000
fl1	python frul.py out.json scene=lea dt=.1 && cp out.json out1.json && python frul.py out.json scene=lea dt=.05
fl2	python frul.py out.json scene=lea dt=.05 rho=1000
fs2	python frul.py out.json scene=str dt=.05 rho=1000
fs1	python frul.py out.json scene=str dt=.05
fu1	python frul.py out.json scene=sud dt=.05
fu2	python frul.py out.json scene=sud dt=.05 rho=1000
