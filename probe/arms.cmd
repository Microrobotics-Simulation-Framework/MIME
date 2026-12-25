s16g0	python mf.py slab 16 0 0.3,0.03,1e-3 star,star32,starsc32,diag,poly_5,poly_20 out.json
s16g3	python mf.py slab 16 0.001 0.3,0.03,1e-3,1e-8 star,star32,diag,poly_5,poly_20 out.json
s16g2	python mf.py slab 16 0.01 0.3,0.03,1e-3,1e-8 star,star32,diag,poly_5,poly_20 out.json
m16g0	python mf.py boxmix 16 0 0.3,0.03,1e-3 star,star32,starsc32,diag,poly_5,poly_20 out.json
m16g3	python mf.py boxmix 16 0.001 0.3,0.03,1e-3,1e-8 star,star32,diag,poly_5,poly_20 out.json
m16g2	python mf.py boxmix 16 0.01 0.3,0.03,1e-3,1e-8 star,star32,diag,poly_5,poly_20 out.json
m16a3	python mf.py boxmix 16 -0.001 0.3,0.03,1e-3,1e-8 star,diag,poly_5,poly_20 out.json
