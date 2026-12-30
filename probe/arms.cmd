r9ref-4-pair-100-a	mkdir -p out && python run.py out/pair_100_A1.json scene=pair rho=100 dt=.0125 twin=4 g_lay=.02 g_laywall=.04 && python run.py out/pair_100_A0.json scene=pair rho=100 dt=.00625 twin=8 g_lay=.02 g_laywall=.04
r9ref-4-pair-100-c	mkdir -p out && python run.py out/pair_100_Ah.json scene=pair rho=100 dt=.003125 twin=16 g_lay=.02 g_laywall=.04
r9ref-4-pair-100-b	mkdir -p out && python run.py out/pair_100_B0.json scene=pair rho=100 dt=.00625 twin=8 g_lay=.012 g_laywall=.03 g_film=.25 d=.0014
r9ref-4-pair-1000-a	mkdir -p out && python run.py out/pair_1000_A1.json scene=pair rho=1000 dt=.0125 twin=4 g_lay=.02 g_laywall=.04 && python run.py out/pair_1000_A0.json scene=pair rho=1000 dt=.00625 twin=8 g_lay=.02 g_laywall=.04
r9ref-4-pair-1000-c	mkdir -p out && python run.py out/pair_1000_Ah.json scene=pair rho=1000 dt=.003125 twin=16 g_lay=.02 g_laywall=.04
r9ref-4-pair-1000-b	mkdir -p out && python run.py out/pair_1000_B0.json scene=pair rho=1000 dt=.00625 twin=8 g_lay=.012 g_laywall=.03 g_film=.25 d=.0014
