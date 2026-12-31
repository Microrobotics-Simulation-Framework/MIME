r10ju3-6-disc	mkdir -p out ; python se.py disc-glide FLAGSHIP N=7 dt=.005 lay=G tag=disc-glide_FLAGSHIP_k ; python se.py disc-spin FLAGSHIP N=7 dt=.005 lay=G tag=disc-spin_FLAGSHIP_k ; true
r10ju3-6-shot-d	mkdir -p out ; python se.py shot FLAGSHIP N=5 dt=.00125 c=.0125 scenes=scenes3.json tag=shot_FLAGSHIP_d ; true
r10ju3-6-shotoff-d	mkdir -p out ; python se.py shot-off FLAGSHIP N=5 dt=.00125 c=.0125 scenes=scenes3.json tag=shot-off_FLAGSHIP_d ; true
