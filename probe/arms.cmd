ends	python sw4.py scene=fresh_sdn_995219,fresh_stp_995219,fresh_spb_995219 rho=100,1000 r=E02@.1:E10@.1
uneven	python sw4.py scene=fresh_sdn_995219,fresh_frb_995219,fresh_spb_995219 rho=100,1000 r=X@.1:F@.05 prog=triu.py
inside	python sw4.py scene=fresh_stp_995219 rho=1,10,100,1000 r=X@.08:F@.04
