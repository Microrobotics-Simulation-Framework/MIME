k0	MIX=6 python -W ignore sft.py dense lat_midf_x.json form=lat store=mid dt=.05 T=.8 fine=1
k1	DROP=1e-11 MIX=6 python -W ignore sft.py tail tail_str_midx.json form=str store=mid dt=.05
k2	DROP=1e-11 MIX=6 python -W ignore sft.py tail tail_str_midx_h.json form=str store=mid dt=.025
k3	MIX=6 python -W ignore sft.py tail tail_lat_midx.json form=lat store=mid dt=.05 fine=1
