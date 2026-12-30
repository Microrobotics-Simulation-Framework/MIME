x0	python -W ignore run4.py two-100-10-0.03-0 n=6 top=6 tag=x03_u0
x1	python -W ignore run4.py two-100-10-0.03-0 n=6 top=6 under=1 tag=x03_u1
x2	python -W ignore run4.py two-100-10-0.01-0 n=6 top=6 tag=x01_u0
x3	python -W ignore run4.py two-100-10-0.01-0 n=6 top=6 under=1 tag=x01_u1
x4	python -W ignore run4.py block-100-0.35-0 n=6 top=6 under=1 tag=blk_u1 && python -W ignore run4.py sheet-100-0.1-3.0-0.1-0 n=6 top=6 under=1 tag=sht_u1 && python -W ignore run4.py sheet-100-0.1-3.0-0.1-0 n=6 top=6 tag=sht_u0
