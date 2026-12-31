r10tst-5-pointface-b	mkdir -p out ; python ref.py point-face FLAGSHIP dt=0.003125 ; true
r10tst-5-pointface-m	mkdir -p out ; python ref.py point-face FLAGSHIP dt=0.00625 f=.7 ; true
r10tst-5-discglide	mkdir -p out ; python ref.py disc-glide FLAGSHIP mode=back dt=.05 order=1 ; python ref.py disc-glide FLAGSHIP mode=back dt=.05 order=2 ; python ref.py disc-glide FLAGSHIP mode=back dt=.025 order=1 ; python ref.py disc-glide FLAGSHIP mode=back dt=.025 order=2 ; true
