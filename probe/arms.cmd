g0	DROP=1e-11 python -W ignore sft.py dense str_mid_h.json form=str store=mid dt=.025
g1	DROP=1e-11 python -W ignore sft.py release rel_str_mid_h.json form=str store=mid dt=.025 T=1
g2	python -W ignore sft.py dense lat_midf_h.json form=lat store=mid dt=.025 T=.4 fine=1
g3	DROP=1e-11 python -W ignore sft.py dense str_mid_c.json form=str store=mid dt=.05 h=.5 T=.6
g4	DROP=1e-11 python -W ignore sft.py dense str_mid_G.json form=str store=mid dt=.05 Gx=1.1
g5	DROP=1e-11 python -W ignore sft.py softer sof_str_mid.json form=str store=mid dt=.05 T=.8
g6	DROP=1e-11 python -W ignore sft.py softer sof_str_grid.json form=str store=grid dt=.05 T=.8
