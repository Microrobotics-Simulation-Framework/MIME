mP0	python lay.py 16 P 0 M=256 && python lay.py 16 P 0 M=65536 && python lay.py 16 P 0 M=1e8
eP0	python lay.py 8 P 0 event && python lay.py 16 P 0 event
mF01	python lay.py 16 F 0.1 M=256 && python lay.py 16 F 0.1 M=65536 && python lay.py 16 F 0.1 M=1e8
eF01	python lay.py 8 F 0.1 event && python lay.py 16 F 0.1 event
mF001	python lay.py 16 F 0.01 M=256 && python lay.py 16 F 0.01 M=65536 && python lay.py 16 F 0.01 M=1e8
eF001	python lay.py 8 F 0.01 event && python lay.py 16 F 0.01 event
