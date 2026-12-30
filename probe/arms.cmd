f0	python -W ignore sft.py release rel_lat_midf.json form=lat store=mid dt=.05 T=.8 fine=1
f1	python -W ignore sft.py dense lat_midf.json form=lat store=mid dt=.05 T=.8 fine=1
f2	python -W ignore sft.py dense lat_bookf.json form=lat store=book dt=.05 T=.8 fine=1
f3	DROP=1e-11 python -W ignore sft.py hard hard_str_midf.json form=str store=mid dt=.05 fine=1
