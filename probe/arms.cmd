r10ju3-q9b-near	mkdir -p out ; python spike3.py out/K__near.json mode=near ; true
r10ju3-q9b-swap	mkdir -p out ; python spike3.py out/K__swap.json mode=swap ; true
r10ju3-q9b-half	mkdir -p out ; python jump3.py fresh.json C1 FLAGSHIP 0.05 out/K__half.json march=12 along=1 window=0.00333333 level=.5 lines=3-4 places=20 s0=-0.0062439716 ; true
