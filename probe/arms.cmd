p1	python sw.py scene=fresh_mov_198494 rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96
p2	python sw.py scene=spb rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96,.37:.21
p3	python sw.py scene=sud rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96,.37:.21
h1	python sw.py scene=fresh_mov_198494,fresh_spb_198494,fresh_frb_198494 rho=1000 dt=.025 h=.5
h2	python sw.py scene=fresh_mov_198494 rho=1000 dt=.0125 h=.5
