g03_t10_r4_1	python run3.py g03_t10_r4_1 rf=0.97 tz=0.1 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=1
g03_t10_r4_2	python run3.py g03_t10_r4_2 rf=0.97 tz=0.1 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=2
g03_t10_r4_3	python run3.py g03_t10_r4_3 rf=0.97 tz=0.1 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=3
g03_t03_r4_1	python run3.py g03_t03_r4_1 rf=0.97 tz=0.03 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=1
g03_t03_r4_2	python run3.py g03_t03_r4_2 rf=0.97 tz=0.03 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=2
g03_t03_r4_3	python run3.py g03_t03_r4_3 rf=0.97 tz=0.03 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=3
g10_t03_r4_2	python run3.py g10_t03_r4_2 rf=0.9 tz=0.03 L=4 sr=.015625 sf=.125 sc=.25 beta=2 ng=6 nq=8 seed=2
g10_t10_r3_2	python run3.py g10_t10_r3_2 rf=.9 tz=.1 L=3 sr=.03125 sf=.0625 sc=.0625 beta=1 seed=2 ng=6 nq=8
z3em3_L1	python run3.py z3em3_L1_n4 rf=.97 tz=0.003 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=4 nq=8 lifts=whole+plain ; python run3.py z3em3_L1_n8 rf=.97 tz=0.003 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=8 nq=8 lifts=whole+plain
z3em3_L2	python run3.py z3em3_L2_n6 rf=.97 tz=0.003 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=1 ng=6 nq=8 lifts=whole+plain
z3em4_L1	python run3.py z3em4_L1_n4 rf=.97 tz=0.0003 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=4 nq=8 lifts=whole+plain ; python run3.py z3em4_L1_n8 rf=.97 tz=0.0003 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=8 nq=8 lifts=whole+plain
z3em4_L2	python run3.py z3em4_L2_n6 rf=.97 tz=0.0003 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=1 ng=6 nq=8 lifts=whole+plain
z3em6_L1	python run3.py z3em6_L1_n4 rf=.97 tz=3e-06 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=4 nq=8 lifts=whole+plain ; python run3.py z3em6_L1_n8 rf=.97 tz=3e-06 L=1 sr=.125 sf=.25 sc=.25 beta=1 seed=1 ng=8 nq=8 lifts=whole+plain
z3em6_L2	python run3.py z3em6_L2_n6 rf=.97 tz=3e-06 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=1 ng=6 nq=8 lifts=whole+plain
