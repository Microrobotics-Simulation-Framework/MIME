r10ju3-4-disc	mkdir -p out ; python se.py disc-glide FLAGSHIP N=7 dt=.005 lay=G tag=disc-glide_FLAGSHIP_g ; python se.py disc-spin FLAGSHIP N=7 dt=.005 lay=G tag=disc-spin_FLAGSHIP_g ; true
r10ju3-4-disc-h	mkdir -p out ; python se.py disc-glide HARD N=7 dt=.005 lay=G tag=disc-glide_HARD_g ; python se.py disc-spin HARD N=7 dt=.005 lay=G tag=disc-spin_HARD_g ; true
r10ju3-4-shot-n	mkdir -p out ; python se.py shot FLAGSHIP N=8 dt=.01 c=.1 lay=H scenes=scenes3.json tag=shot_FLAGSHIP_n ; true
r10ju3-4-shotoff-n	mkdir -p out ; python se.py shot-off FLAGSHIP N=8 dt=.01 c=.1 lay=H scenes=scenes3.json tag=shot-off_FLAGSHIP_n ; true
r10ju3-4-shot-hn	mkdir -p out ; python se.py shot HARD N=8 dt=.005 c=.05 scenes=scenes3.json tag=shot_HARD_n ; true
r10ju3-4-meet-hn	mkdir -p out ; python se.py meet HARD N=8 dt=.01 c=.1 tag=meet_HARD_n ; true
r10ju3-4-pair-hc	mkdir -p out ; python se.py pair HARD N=8 dt=.0025 c=.04 tag=pair_HARD_c ; true
