mov0l	python sw.py scene=fresh_mov_446504 rho=100 dt=.05,.025,.0125
spb0l	python sw.py scene=fresh_spb_446504 rho=100 dt=.05,.025,.0125 && python sw.py scene=fresh_spb_446504 rho=1,10 dt=.05,.025
frb0l	python sw.py scene=fresh_frb_446504 rho=100 dt=.05,.025,.0125 && python sw.py scene=fresh_frb_446504 rho=1,10 dt=.05,.025
frp0l	python sw.py scene=fresh_frp_446504 rho=100 dt=.05,.025,.0125 && python sw.py scene=fresh_frp_446504 rho=1,10 dt=.05,.025
sud0l	python sw.py scene=fresh_sud_446504 rho=100 dt=.05,.025,.0125 && python sw.py scene=fresh_sud_446504 rho=1,10 dt=.05,.025
