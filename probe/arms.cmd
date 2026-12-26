r5fs3_w1	python s3.py out.json gap=.1 lev=1 size=1,1,1 L=2 n=4 rows=massi max=130
r5fs3_w2	python s3.py out.json gap=.1 lev=2 size=1,1,1 L=2 n=4 rows=massi max=130
r5fs3_w3	python s3.py out.json gap=.1 lev=3 size=1,1,1 L=2 n=3 rows=massi max=130
r5fs3_v3	python s3.py out.json gap=.05 lev=3 size=1,1,1 L=2 n=3 rows=massi max=130
r5fs3_c0	python s3.py out.json gap=.1 lev=0 size=1,1,1 n=5 rows=diagi,massi max=130
r5fs3_c2	python s3.py out.json gap=.1 lev=2 size=1,1,1 n=5 rows=diagi,massi max=130
r5fs3_c3	python s3.py out.json gap=.01 lev=2 size=1,1,1 n=4 rows=massi max=130
r5fs3_refL	python ref.py out.json .1:4:2:3:2 .1:8:1.7:4:2 .05:4:2:3:2 .05:8:1.7:4:2
