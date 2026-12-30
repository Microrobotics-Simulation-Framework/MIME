b0	python -W ignore sft.py dense lat_book_m2.json form=lat store=book dt=.05 m=2 T=.8
b1	python -W ignore sft.py dense lat_book_h.json form=lat store=book dt=.025 T=.5
b2	DROP=1e-11 python -W ignore sft.py dense str_book_m2.json form=str store=book dt=.05 m=2
b3	DROP=1e-11 python -W ignore sft.py dense str_book_h.json form=str store=book dt=.025
b4	DROP=1e-11 python -W ignore sft.py dense str_book_sub2.json form=str store=book dt=.05 sub=2
b5	DROP=1e-11 python -W ignore sft.py dense str_book_G.json form=str store=book dt=.05 Gx=1.1
b6	DROP=1e-11 python -W ignore sft.py dense str_book_fault.json form=str store=pts dt=.05 fault=1 T=.7
b7	DROP=1e-11 python -W ignore sft.py dense str_grid_h.json form=str store=grid dt=.025
