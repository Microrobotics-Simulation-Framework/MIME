r9los-a0	python -W ignore los.py hong8_.05.json scene=rnd_r0_tu rho=1000 dt=.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 hong=8
r9los-a1	python -W ignore los.py hong8_.025.json scene=rnd_r0_tu rho=1000 dt=.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 hong=8 n=5
r9los-a2	python -W ignore los.py hong8_.0125.json scene=rnd_r0_tu rho=1000 dt=.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 hong=8 n=6
r9los-b0	python -W ignore los.py ng8_.05.json scene=rnd_r0_tu rho=1000 dt=.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 ng=8 n=4
r9los-b1	python -W ignore los.py ng8_.025.json scene=rnd_r0_tu rho=1000 dt=.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 ng=8 n=4
r9los-b2	python -W ignore los.py ng8_.0125.json scene=rnd_r0_tu rho=1000 dt=.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 ng=8 n=4
r9los-c0	python -W ignore los.py sub4_.05.json scene=rnd_r0_tu rho=1000 dt=.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 sub=4
r9los-c1	python -W ignore los.py sub4_.025.json scene=rnd_r0_tu rho=1000 dt=.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 sub=4 n=5
r9los-c2	python -W ignore los.py sub4_.0125.json scene=rnd_r0_tu rho=1000 dt=.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 sub=4 n=6
r9los-d0	python -W ignore los.py lay1_.05.json scene=rnd_r0_tu rho=1000 dt=.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=1 map=1 && python -W ignore los.py lay1_.025.json scene=rnd_r0_tu rho=1000 dt=.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=1 map=1
r9los-d1	python -W ignore los.py lay1_.0125.json scene=rnd_r0_tu rho=1000 dt=.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=1 map=1
r9los-g0	python -W ignore los.py layh_.05.json scene=rnd_r0_tu rho=1000 dt=.05 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=.5 map=1 && python -W ignore los.py layh_.025.json scene=rnd_r0_tu rho=1000 dt=.025 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=.5 map=1
r9los-g1	python -W ignore los.py layh_.0125.json scene=rnd_r0_tu rho=1000 dt=.0125 t0=.3 start=flow/rnd_r0_tu_1000.npz look=.785 lay=.5 map=1
