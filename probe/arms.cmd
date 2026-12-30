a0	python -W ignore sft.py dense lat_grid.json form=lat store=grid dt=.05 T=.8
a1	python -W ignore sft.py dense lat_pts.json form=lat store=pts dt=.05
a2	python -W ignore sft.py dense lat_book.json form=lat store=book dt=.05
a3	DROP=1e-11 python -W ignore sft.py dense str_grid.json form=str store=grid dt=.05
a4	DROP=1e-11 python -W ignore sft.py dense str_pts.json form=str store=pts dt=.05
a5	DROP=1e-11 python -W ignore sft.py dense str_book.json form=str store=book dt=.05
