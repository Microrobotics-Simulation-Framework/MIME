r10tst-10-three	mkdir -p out ; python ref.py three FLAGSHIP mode=back dt=.05 order=1 ; python ref.py three FLAGSHIP mode=back dt=.05 order=2 ; python ref.py three FLAGSHIP mode=back dt=.025 order=1 ; python ref.py three FLAGSHIP mode=back dt=.025 order=2 ; true
r10tst-10-corner	mkdir -p out ; python ref.py corner FLAGSHIP mode=back dt=.05 order=1 ; python ref.py corner FLAGSHIP mode=back dt=.05 order=2 ; python ref.py corner FLAGSHIP mode=back dt=.025 order=1 ; python ref.py corner FLAGSHIP mode=back dt=.025 order=2 ; true
r10tst-10-tilt	mkdir -p out ; python ref.py tilt FLAGSHIP mode=back dt=.05 order=1 g_laywall=.02 ; python ref.py tilt FLAGSHIP mode=back dt=.05 order=2 g_laywall=.02 ; python ref.py tilt FLAGSHIP mode=back dt=.025 order=1 g_laywall=.02 ; python ref.py tilt FLAGSHIP mode=back dt=.025 order=2 g_laywall=.02 ; true
r10tst-10-faces	mkdir -p out ; python ref.py faces FLAGSHIP mode=back dt=.05 order=1 ; python ref.py faces FLAGSHIP mode=back dt=.05 order=2 ; python ref.py faces FLAGSHIP mode=back dt=.025 order=1 ; python ref.py faces FLAGSHIP mode=back dt=.025 order=2 ; true
r10tst-10-pointface	mkdir -p out ; python ref.py point-face FLAGSHIP mode=back dt=.05 order=1 ; python ref.py point-face FLAGSHIP mode=back dt=.05 order=2 ; python ref.py point-face FLAGSHIP mode=back dt=.025 order=1 ; python ref.py point-face FLAGSHIP mode=back dt=.025 order=2 ; true
r10tst-10-pair	mkdir -p out ; python ref.py pair FLAGSHIP mode=back dt=.05 order=1 ; python ref.py pair FLAGSHIP mode=back dt=.05 order=2 ; python ref.py pair FLAGSHIP mode=back dt=.025 order=1 ; python ref.py pair FLAGSHIP mode=back dt=.025 order=2 ; true
r10tst-10-meet-ha	mkdir -p out ; python ref.py meet HARD c=.1 dt=.0125 gmin=3e-7 ; true
r10tst-10-meet-hb	mkdir -p out ; python ref.py meet HARD c=.05 dt=.00625 gmin=3e-7 ; true
r10tst-10-meet-hm	mkdir -p out ; python ref.py meet HARD c=.1 dt=.0125 f=.7 gmin=3e-7 ; true
r10tst-10-meetoff-ha	mkdir -p out ; python ref.py meet-off HARD c=.1 dt=.0125 gmin=3e-7 ; true
r10tst-10-meetoff-hb	mkdir -p out ; python ref.py meet-off HARD c=.05 dt=.00625 gmin=3e-7 ; true
