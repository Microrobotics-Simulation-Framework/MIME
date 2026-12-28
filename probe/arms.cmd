mv1	python sw.py scene=fresh_mov_198494 rho=1,100,300,1000 dt=.05,.025
mv2	python sw.py scene=fresh_mov_198494 rho=300,1000 dt=.0125
mv3	python sw.py scene=fresh_mov_198494 rho=1000 dt=.0125 T=.55 off=.12:.71,.62:.46
mv4	python sw.py scene=fresh_mov_198494 rho=300,1000 dt=.00625 T=.5
fb1	python sw.py scene=fresh_frb_198494 rho=1,100,300,1000 dt=.05,.025
fb2	python sw.py scene=fresh_frb_198494 rho=300,1000 dt=.0125
fb3	python sw.py scene=fresh_frb_198494 rho=300,1000 dt=.00625 T=.475
sp1	python sw.py scene=fresh_spb_198494 rho=1,100,1000 dt=.05,.025
wl1	python sw.py scene=fresh_wal_198494 rho=1,100,1000 dt=.05,.025
st1	python sw.py scene=fresh_stp_198494 rho=1,100,1000 dt=.05,.025
fp1	python sw.py scene=fresh_frp_198494 rho=1,100,1000 dt=.05,.025
tw1	python sw.py scene=fresh_two_198494 rho=100,1000 dt=.05,.025
