dscA	python sw4.py scene=fresh_dsc_995219 rho=1000 T=.4 r=F@.05:X@.1:F@.025:X@.05
dscB	python sw4.py scene=fresh_dsc_995219 rho=1,10,100 T=.4 r=F@.05:X@.1
sdn	python sw4.py scene=fresh_sdn_995219 rho=1,10,100,1000 r=F@.05:X@.1:F@.025:X@.05
mov	python sw4.py scene=fresh_mov_995219 rho=1,10,100,1000 r=F@.05:X@.1:F@.025:X@.05
stp	python sw4.py scene=fresh_stp_995219 rho=1,10,100,1000 r=F@.05:X@.1:F@.025:X@.05
