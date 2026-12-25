k-100-0	mkdir -p out && python run.py win side 0 1 100 Qk 4,7,10,13 1
k-100-1	mkdir -p out && python run.py win side 1 1 100 Qk 4,7,10,13 1
k-100-20	mkdir -p out && BIRTH=1 python run.py win side 20 1 100 Qk 4,7,10,13 1
k-100-21	mkdir -p out && BIRTH=1 python run.py win side 21 1 100 Qk 4,7,10,13 1
k-1000-0	mkdir -p out && python run.py win side 0 1 1000 Qk 4,7,10,13 1
k-1000-1	mkdir -p out && python run.py win side 1 1 1000 Qk 4,7,10,13 1
k-1000-20	mkdir -p out && BIRTH=1 python run.py win side 20 1 1000 Qk 4,7,10,13 1
k-1000-21	mkdir -p out && BIRTH=1 python run.py win side 21 1 1000 Qk 4,7,10,13 1
rest	mkdir -p out && python run.py step side 5 5 Qk,Qo 1
