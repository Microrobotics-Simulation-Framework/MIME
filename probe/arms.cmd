frb3	python sw.py scene=fresh_frb_198494 rho=1,10,100 dt=.05,.025 h=.5
frp3	python sw.py scene=fresh_frp_198494 rho=1,10,100 dt=.05,.025 h=.5
wal3	python sw.py scene=fresh_wal_198494 rho=1,10,100 dt=.05,.025 h=.5
two3	python sw.py scene=fresh_two_198494 rho=100 dt=.05,.025 h=.5
L1	python sw.py scene=fresh_mov_198494 rho=300,1000 dt=.025 off=.12:.71,.62:.46,.87:.96
L2	python sw.py scene=sud rho=100 dt=.025 off=.12:.71,.62:.46,.87:.96
