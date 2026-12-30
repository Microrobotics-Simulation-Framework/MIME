r9los-w2	python -W ignore los.py b100_.0125.json scene=rnd_r0_tu rho=100 dt=.0125 look=.785
r9los-w3	python -W ignore los.py cap5_.05.json scene=rnd_r0_tu rho=100 dt=.05 look=.785 cap=5 map=1
r9los-w4	python -W ignore los.py cap5_.025.json scene=rnd_r0_tu rho=100 dt=.025 look=.785 cap=5
r9los-r0	python -W ignore los.py b_.05.json scene=rnd_r50_tu rho=1000 dt=.05 look=.785 map=1
r9los-r1	python -W ignore los.py b_.025.json scene=rnd_r50_tu rho=1000 dt=.025 look=.785
r9los-r2	python -W ignore los.py b_.0125.json scene=rnd_r50_tu rho=1000 dt=.0125 look=.785 n=24
