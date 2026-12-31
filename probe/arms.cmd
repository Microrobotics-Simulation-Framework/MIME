r10ju3-2-off-a	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.01 c=.1 rot=.5 tag=meet-off_FLAGSHIP_a ; true
r10ju3-2-off-b	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 rot=.5 tag=meet-off_FLAGSHIP_b ; true
r10ju3-2-off-n	mkdir -p out ; python se.py meet-off FLAGSHIP N=8 dt=.01 c=.1 rot=.5 tag=meet-off_FLAGSHIP_n ; true
r10ju3-2-off-ha	mkdir -p out ; python se.py meet-off HARD N=6 dt=.01 c=.1 rot=.5 tag=meet-off_HARD_a ; true
r10ju3-2-off-hb	mkdir -p out ; python se.py meet-off HARD N=6 dt=.005 c=.05 rot=.5 tag=meet-off_HARD_b ; true
r10ju3-2-meet-ha	mkdir -p out ; python se.py meet HARD N=6 dt=.01 c=.1 tag=meet_HARD_a ; true
r10ju3-2-shots	mkdir -p out ; python se.py shot FLAGSHIP N=6 dt=.01 c=.1 scenes=scenes3.json tag=shot_FLAGSHIP_a ; python se.py shot-off FLAGSHIP N=6 dt=.01 c=.1 scenes=scenes3.json tag=shot-off_FLAGSHIP_a ; true
r10ju3-2-shot-h	mkdir -p out ; python se.py shot HARD N=6 dt=.005 c=.05 scenes=scenes3.json tag=shot_HARD_b ; true
r10ju3-2-shotoff-h	mkdir -p out ; python se.py shot-off HARD N=6 dt=.005 c=.05 scenes=scenes3.json tag=shot-off_HARD_b ; true
