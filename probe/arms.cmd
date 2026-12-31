r10ssv-10-agb	python -W ignore jref.py rm agb rm_agb_0.00625.npz dt=0.00625 order=2; python -W ignore jref.py al agb al_agb_0.0125.npz dt=0.0125
r10ssv-10-s	python -W ignore ssv.py spike S btb s_btb.json cell=.25 dt=.025 i=39; python -W ignore ssv.py spike S agb s_agb.json cell=.25 dt=.025 i=7; python -W ignore ssv.py spike S bgb s_bgb.json cell=.25 dt=.025 i=39
