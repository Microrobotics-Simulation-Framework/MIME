g10_t10_L2_1	python run3.py g10_t10_L2_1 rf=.9 tz=.1 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=1
g10_t10_L2_2	python run3.py g10_t10_L2_2 rf=.9 tz=.1 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=2
g10_t10_L2_3	python run3.py g10_t10_L2_3 rf=.9 tz=.1 L=2 sr=.0625 sf=.125 sc=.125 beta=1 seed=3
g10_t03_rim3_1	python run3.py g10_t03_rim3_1 rf=0.9 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1
g10_t03_rim3_2	python run3.py g10_t03_rim3_2 rf=0.9 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=2
g10_t03_rim3_3	python run3.py g10_t03_rim3_3 rf=0.9 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=3
g03_t10_rim3_1	python run3.py g03_t10_rim3_1 rf=0.97 tz=0.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1
g03_t10_rim3_2	python run3.py g03_t10_rim3_2 rf=0.97 tz=0.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=2
g03_t10_rim3_3	python run3.py g03_t10_rim3_3 rf=0.97 tz=0.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=3
g03_t03_rim3_1	python run3.py g03_t03_rim3_1 rf=0.97 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1
g03_t03_rim3_2	python run3.py g03_t03_rim3_2 rf=0.97 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=2
g03_t03_rim3_3	python run3.py g03_t03_rim3_3 rf=0.97 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=3
g10_t03_plain	python run3.py g10_t03_plain rf=0.9 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1 lift=plain
g03_t03_plain	python run3.py g03_t03_plain rf=0.97 tz=0.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1 lift=plain
poly	python run3.py poly rf=.97 tz=.1 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1 ns=128 nr=5
pts	python run3.py pts rf=.97 tz=.03 L=3 sr=.03125 sf=.125 sc=.25 beta=2 seed=1 ng=6 nq=9
r0	python run3.py r0_whole_2 kind=rod rod=0.35 rim=0.9 al=0.05 L=2 Lface=1 seed=1 lift=whole ; python run3.py r0_whole_3 kind=rod rod=0.35 rim=0.9 al=0.05 L=3 Lface=2 seed=1 lift=whole ; python run3.py r0_plain_2 kind=rod rod=0.35 rim=0.9 al=0.05 L=2 Lface=1 seed=1 lift=plain ; python run3.py r0_plain_3 kind=rod rod=0.35 rim=0.9 al=0.05 L=3 Lface=2 seed=1 lift=plain
r1	python run3.py r1_whole_2 kind=rod rod=0.35 rim=0.9 al=0.02 L=2 Lface=1 seed=1 lift=whole ; python run3.py r1_whole_3 kind=rod rod=0.35 rim=0.9 al=0.02 L=3 Lface=2 seed=1 lift=whole ; python run3.py r1_plain_2 kind=rod rod=0.35 rim=0.9 al=0.02 L=2 Lface=1 seed=1 lift=plain ; python run3.py r1_plain_3 kind=rod rod=0.35 rim=0.9 al=0.02 L=3 Lface=2 seed=1 lift=plain
r2	python run3.py r2_whole_2 kind=rod rod=0.35 rim=0.9 al=0.005 L=2 Lface=1 seed=1 lift=whole ; python run3.py r2_whole_3 kind=rod rod=0.35 rim=0.9 al=0.005 L=3 Lface=2 seed=1 lift=whole ; python run3.py r2_plain_2 kind=rod rod=0.35 rim=0.9 al=0.005 L=2 Lface=1 seed=1 lift=plain ; python run3.py r2_plain_3 kind=rod rod=0.35 rim=0.9 al=0.005 L=3 Lface=2 seed=1 lift=plain
