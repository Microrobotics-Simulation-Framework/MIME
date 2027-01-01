r10ju3-v1a-xr2-f-m	mkdir -p out ; python ref.py R2 FLAGSHIP dt=0.0125 f=.7 ; true
r10ju3-v1a-ys1-f	mkdir -p out ; python ref.py S1 FLAGSHIP mode=back dt=.05 order=1 ; python ref.py S1 FLAGSHIP mode=back dt=.05 order=2 ; python ref.py S1 FLAGSHIP mode=back dt=.025 order=1 ; python ref.py S1 FLAGSHIP mode=back dt=.025 order=2 ; true
