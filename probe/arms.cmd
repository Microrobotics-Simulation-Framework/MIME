r9flm-4-d2	mkdir -p out && python run.py out/d2.json scene=thin gap=.001 d=.005 roll=1 dt=.00625 g_lay=.02 g_laywall=.05
r9flm-4-a0	mkdir -p out && python run.py out/a0.json scene=thin gap=.01 dt=.05 order=1 g_lay=.02 g_laywall=.05
r9flm-4-e1	mkdir -p out && python run.py out/e1.json scene=three gap=.001 d=.004 dt=.003125 g_lay=.02 g_laywall=.05
r9flm-4-k1	mkdir -p out && python run.py out/k1.json scene=corner rho=100 dt=.00625 g_lay=.02 g_laywall=.05
r9flm-4-k2	mkdir -p out && python run.py out/k2.json scene=strand rho=100 dt=.00625 g_lay=.02 g_laywall=.05
