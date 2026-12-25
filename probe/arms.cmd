tip	python -W ignore rw7.py tip 8 0-30 P,Z:0.1 1e-6 out.json
tip2	python -W ignore rw7.py tip 8 100-130 P,Z:0.1 1e-6 out.json
pinch	python -W ignore rw7.py pinch 8 20-40 P,Z:0.1 1e-6 out.json
hcross	python -W ignore rw7.py hcross 8 20-40 P,Z:0.1 1e-6 out.json
hole	python -W ignore rw7.py hole 8 0-10 P,Z:0.1 0.5,0.01,0.0001,0 out.json
plate8	python -W ignore rw7.py plate 8 0-12 P,Z:0.1,Z:0.01 0 out.json
plate16	python -W ignore rw7.py plate 16 0-12 P,Z:0.1,Z:0.01 0 out.json
