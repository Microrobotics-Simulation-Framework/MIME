r10ju3-3-meet-pp	mkdir -p out ; python se.py meet FLAGSHIP N=6 dt=.005 c=.05 pf=1.01 tag=meet_p1.01 ; true
r10ju3-3-off-pp	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 rot=.5 pf=1.01 tag=meet-off_p1.01 ; true
r10ju3-3-meet-pm	mkdir -p out ; python se.py meet FLAGSHIP N=6 dt=.005 c=.05 pf=.99 tag=meet_p.99 ; true
r10ju3-3-off-pm	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 rot=.5 pf=.99 tag=meet-off_p.99 ; true
r10ju3-3-off-sp	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 rot=.5 sy=.01 tag=meet-off_s.01 ; true
r10ju3-3-off-sm	mkdir -p out ; python se.py meet-off FLAGSHIP N=6 dt=.005 c=.05 rot=.5 sy=-.01 tag=meet-off_s-.01 ; true
r10ju3-3-disc	mkdir -p out ; python se.py disc-glide FLAGSHIP N=6 dt=.005 tag=disc-glide_FLAGSHIP_a ; python se.py disc-spin FLAGSHIP N=6 dt=.005 tag=disc-spin_FLAGSHIP_a ; true
r10ju3-3-disc-h	mkdir -p out ; python se.py disc-glide HARD N=6 dt=.005 tag=disc-glide_HARD_a ; python se.py disc-spin HARD N=6 dt=.005 tag=disc-spin_HARD_a ; true
