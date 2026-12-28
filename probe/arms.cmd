c1	python sw.py scene=fresh_mov_198494 rho=1000,300 dt=.0125 T=.55
c2	python sw.py scene=fresh_mov_198494 rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96,.37:.21
c3	python sw.py scene=spb rho=1000 dt=.025 off=.12:.71,.62:.46,.87:.96,.37:.21
c5	python sw.py scene=ali,dia rho=1000 dt=.0125,.025
c6	python sw.py scene=fresh_frb_198494 rho=300,1000 dt=.025,.0125
c7	python sw.py scene=fresh_wal_198494,fresh_frp_198494 rho=100,1000 dt=.025
c8	python sw.py scene=fresh_two_198494 rho=1000 dt=.05,.025
c9	python sw.py scene=fresh_spb_198494 rho=1,100,1000 dt=.025
