r10ju3-x9a-td1-h	mkdir -p out ; python se.py D1 HARD N=7 lay=G dt=.005 scenes=fresh.json tag=T_D1_HARD_a ; python se.py D1 HARD N=7 lay=G dt=.0025 scenes=fresh.json tag=T_D1_HARD_b ; true
r10ju3-x9a-tp1-h	mkdir -p out ; python se.py P1 HARD N=7 dt=.005 scenes=fresh.json tag=T_P1_HARD_a ; python se.py P1 HARD N=7 dt=.0025 c=.04 scenes=fresh.json tag=T_P1_HARD_b ; true
r10ju3-x9a-tm1-h	mkdir -p out ; python se.py M1 HARD N=6 dt=.01 c=.1 scenes=fresh.json tag=T_M1_HARD_a ; python se.py M1 HARD N=6 dt=.005 c=.05 scenes=fresh.json tag=T_M1_HARD_b ; true
