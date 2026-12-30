m0	DROP=1e-11 MIX=6 python -W ignore sft.py turner turn_mid.json form=str store=mid dt=.05
m1	DROP=1e-11 MIX=6 python -W ignore sft.py turner turn_mid_h.json form=str store=mid dt=.025
m2	DROP=1e-11 MIX=6 python -W ignore sft.py turner turn_mid_e1.json form=str store=mid dt=.05 e=.1
m3	DROP=1e-11 python -W ignore sft.py turner turn_book.json form=str store=book dt=.05
m4	DROP=1e-11 MIX=6 python -W ignore sft.py turner_soft turnsoft_mid.json form=str store=mid dt=.05
m5	MIX=6 python -W ignore sft.py turner turn_lat_mid.json form=lat store=mid dt=.05 fine=1
