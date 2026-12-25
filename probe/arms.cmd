seal0	python -W ignore seal.py 0 4
seal1	python -W ignore seal.py 1 5
seal2	python -W ignore seal.py 2 6
seal3	python -W ignore seal.py 3 7
shut-ox	python -W ignore mot.py shut 32,128,512 form=all ox=0.15 L=.35
shut-ox2	python -W ignore mot.py shut 32,128,512 form=all ox=0.08 L=.35
tri-own	python -W ignore mot.py tri 32,128,512 form=xown
tri-spl	python -W ignore mot.py tri 32,128 form=xsplit
tri-pres	python -W ignore mot.py tri 512 form=pres
tri-fine	python -W ignore mot.py tri 128 form=all fine=.5
box-pres	python -W ignore mot.py box 512 form=pres
fast-pres	python -W ignore mot.py fast 512 form=pres
plate-fine	python -W ignore mot.py plate 32,128 form=all,xtie,pres fine=.5 L=.5
gap-fine	python -W ignore mot.py gap 32 form=all,xtie,pres fine=.5
