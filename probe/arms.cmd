r10ju3-y3a-tm3-h	mkdir -p out ; python se.py M3 HARD N=6 rot=0.5 dt=.01 c=.1 scenes=fresh.json tag=T_M3_HARD_a ; python se.py M3 HARD N=6 rot=0.5 dt=.005 c=.05 scenes=fresh.json tag=T_M3_HARD_b ; true
r10ju3-y3a-tr1-h	mkdir -p out ; python se.py R1 HARD N=7 lay=G dt=.01 scenes=fresh.json tag=T_R1_HARD_a ; python se.py R1 HARD N=7 lay=G dt=.005 scenes=fresh.json tag=T_R1_HARD_b ; true
