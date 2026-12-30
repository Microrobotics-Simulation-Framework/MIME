c0	python -W ignore sft.py release rel_lat_book.json form=lat store=book dt=.05 T=1
c1	python -W ignore sft.py release rel_lat_grid.json form=lat store=grid dt=.05 T=.9
c2	DROP=1e-11 python -W ignore sft.py release rel_str_book.json form=str store=book dt=.05 T=2
c3	DROP=1e-11 python -W ignore sft.py release rel_str_grid.json form=str store=grid dt=.05 T=1.5
