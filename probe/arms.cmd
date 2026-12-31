r10ju3-5-shot-c	mkdir -p out ; python se.py shot FLAGSHIP N=6 dt=.0025 c=.025 scenes=scenes3.json tag=shot_FLAGSHIP_c ; true
r10ju3-5-shotoff-c	mkdir -p out ; python se.py shot-off FLAGSHIP N=6 dt=.0025 c=.025 scenes=scenes3.json tag=shot-off_FLAGSHIP_c ; true
r10ju3-5-off-c	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.0025 c=.025 rot=.5 tag=meet-off_FLAGSHIP_c ; true
