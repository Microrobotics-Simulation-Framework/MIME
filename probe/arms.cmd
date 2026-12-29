r7fac-spb	python sw.py scene=spb rho=1000,100 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-mov	python sw.py scene=mov rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-frb	python sw.py scene=frb rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-sof	python sw.py scene=sof rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-fspb	python sw.py scene=fresh_spb_290602 rho=1000,100 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-fmov	python sw.py scene=fresh_mov_290602 rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-ffrb	python sw.py scene=fresh_frb_290602 rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-fwal	python sw.py scene=fresh_wal_290602 rho=1000 dt=.025 nq=10 fac=.7 lad=2,2_4_8
r7fac-base	python sw.py scene=fresh_spb_290602,fresh_mov_290602,fresh_frb_290602,fresh_wal_290602 rho=1000 dt=.025
r7fac-abase	python sw.py scene=spb,sof,fresh_spb_290602,fresh_mov_290602 rho=1000 dt=.025 nq=10 look=0:0:0
r7fac-a1	python sw.py scene=spb,sof rho=1000 dt=.025 look=0:0:0 nq=10 fac=.7 lad=2,2_4_8
r7fac-a2	python sw.py scene=fresh_spb_290602,fresh_mov_290602 rho=1000 dt=.025 look=0:0:0 nq=10 fac=.7 lad=2,2_4_8
