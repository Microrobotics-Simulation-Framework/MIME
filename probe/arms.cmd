t1	python sw5.py scene=fresh_stp_995219 rho=10,100 r=X@.1:X@.05
t2	python sw5.py scene=fresh_stp_995219 rho=1,1000 r=X@.1 & python sw5.py scene=fresh_stp_995219 rho=10,100 r=F@.05 & wait
t3	python sw5.py scene=st05 rho=10,100 r=X@.1:F@.05
t4	python sw5.py scene=st05 rho=1,1000 r=X@.1 & python sw5.py scene=fresh_stp_995219 rho=100 r=X@.1 map=one & python sw5.py scene=st05 rho=100 r=X@.05 & wait
