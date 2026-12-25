bare1	python run3.py bare1 fin=0 L=1 sc=.25 beta=1 seed=1 ng=6 nq=8 ; python run3.py bare1b fin=0 L=1 sc=.25 beta=1 seed=2 ng=6 nq=8 ; python run3.py bare2 fin=0 L=1 sc=.125 beta=1 seed=1 ng=6 nq=8
bare2b	python run3.py bare2b fin=0 L=1 sc=.125 beta=1 seed=2 ng=6 nq=8 ; python run3.py bare2n fin=0 L=1 sc=.125 beta=1 seed=1 ng=6 nq=8 ns=128
bare3	python run3.py bare3 fin=0 L=2 sc=.0625 beta=1 seed=1 ng=6 nq=8
bare3b	python run3.py bare3b fin=0 L=2 sc=.0625 beta=1 seed=2 ng=6 nq=8
bare4	python run3.py bare4 fin=0 L=3 sc=.03125 beta=2 seed=1 ng=6 nq=8
bareh	python run3.py bareh fin=0 h0=.125 L=1 sc=.0625 beta=1 seed=1 ng=6 nq=8
half1	python run3.py half1 rf=.9 tz=.1 h0=.125 L=1 sr=.0625 sf=.125 sc=.125 beta=1 seed=1 ng=6 nq=8
half2	python run3.py half2 rf=.9 tz=.1 h0=.125 L=2 sr=.03125 sf=.0625 sc=.0625 beta=1 seed=1 ng=6 nq=8
f1010	python run3.py f1010 rf=.9 tz=.1 L=3 sr=.03125 sf=.0625 sc=.0625 beta=1 seed=1 ng=6 nq=8
f1003	python run3.py f1003 rf=.9 tz=.03 L=3 sr=.03125 sf=.0625 sc=.0625 beta=1 seed=1 ng=6 nq=8
f0303	python run3.py f0303 rf=.97 tz=.03 L=3 sr=.03125 sf=.0625 sc=.0625 beta=1 seed=1 ng=6 nq=8
