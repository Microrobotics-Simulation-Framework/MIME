h0	python -W ignore sft.py hard hard_lat_midf.json form=lat store=mid dt=.05 T=.6 fine=1
h1	DROP=1e-11 MOST=60 python -W ignore sft.py tail tail_str_mid.json form=str store=mid dt=.05
h2	DROP=1e-11 MOST=40 python -W ignore sft.py tail tail_str_mid_h.json form=str store=mid dt=.025
