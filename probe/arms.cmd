j1	python sw.py scene=fresh_mov_198494 rho=1000 dt=.0125 T=.55 nq=8,16,24
j2	python sw.py scene=fresh_mov_198494 rho=100,300,1000 dt=.00625 T=.5
j3	python sw.py scene=fresh_mov_198494 rho=1000 dt=.0125 T=.55 off=.12:.71,.62:.46 sub=1,4
j4	python sw.py scene=fresh_frb_198494 rho=300,1000 dt=.00625 T=.475
