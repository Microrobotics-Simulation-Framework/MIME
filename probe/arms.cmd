r7m3d-m1	python run.py straight-100-b m1.json steps=2 n=3
r7m3d-m2	python run.py straight-100-b m2.json steps=2 n=4
r7m3d-m3	python run.py ballcar-100-b m3.json steps=2 n=3
r7m3d-m4	python run.py ballcar-100-b m4.json steps=2 n=4
r7m3d-m5	python ptest.py straight-dense-b m5.json "3:4:1 4:4:1 5:4:1"
r7m3d-m6	python ptest.py near-100-b m6.json "3:4:1 4:4:1 6:4:1"
r7m3d-m7	python ptest.py corner-100-b m7.json "3:4:1 4:4:1 6:4:1"
r7m3d-m8	python ptest.py tilted-mid-b m8.json "2:4 2:4:1 3:4:1"
r7m3d-m9	python run.py straight-100-b m9.json T=.5 start=sudden
