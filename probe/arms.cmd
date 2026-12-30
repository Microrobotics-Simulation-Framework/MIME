d0	DROP=1e-11 python -W ignore sft.py hard hard_str_book.json form=str store=book dt=.05
d1	DROP=1e-11 python -W ignore sft.py hard hard_str_grid.json form=str store=grid dt=.05
d2	python -W ignore sft.py hard hard_lat_book.json form=lat store=book dt=.05 T=.8
