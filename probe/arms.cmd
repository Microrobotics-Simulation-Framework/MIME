new500	python -W ignore rig.py new_.05.json scene=rnd_r0_tu rho=1000 dt=0.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785
new250	python -W ignore rig.py new_.025.json scene=rnd_r0_tu rho=1000 dt=0.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785
old125	STRF=strold python -W ignore rig.py old_.0125.json scene=rnd_r0_tu rho=1000 dt=0.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785
new125	python -W ignore rig.py new_.0125.json scene=rnd_r0_tu rho=1000 dt=0.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785
