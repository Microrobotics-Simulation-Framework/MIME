e0	python -W ignore sft.py release rel_lat_mid.json form=lat store=mid dt=.05 T=.8
e1	DROP=1e-11 python -W ignore sft.py release rel_str_mid.json form=str store=mid dt=.05 T=1.5
e2	python -W ignore sft.py dense lat_mid.json form=lat store=mid dt=.05 T=.8
e3	DROP=1e-11 python -W ignore sft.py dense str_mid.json form=str store=mid dt=.05
e4	MOST=2 python -W ignore sft.py release rel_lat_mid2.json form=lat store=mid dt=.05 T=.8
