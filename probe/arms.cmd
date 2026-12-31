r10tst-20-tiltd	mkdir -p out ; python ref.py tilt HARD dt=0.0015625 ; true
r10tst-20-pfd	mkdir -p out ; python ref.py point-face HARD dt=0.0015625 ; true
r10tst-20-tiltc	mkdir -p out ; python ref.py tilt HARD dt=0.003125 ; true
r10tst-20-plain2	mkdir -p out ; python ref.py box-spin HARD mode=back dt=.05 order=1 turn=1 ; python ref.py box-spin HARD mode=back dt=.05 order=2 turn=1 ; python ref.py box-spin HARD mode=back dt=.025 order=1 turn=1 ; python ref.py box-spin HARD mode=back dt=.025 order=2 turn=1 ; python ref.py box-tour HARD mode=back dt=.05 order=1 turn=1 ; python ref.py box-tour HARD mode=back dt=.05 order=2 turn=1 ; python ref.py box-tour HARD mode=back dt=.025 order=1 turn=1 ; python ref.py box-tour HARD mode=back dt=.025 order=2 turn=1 ; python ref.py pair HARD mode=back dt=.05 order=1 ; python ref.py pair HARD mode=back dt=.05 order=2 ; python ref.py pair HARD mode=back dt=.025 order=1 ; python ref.py pair HARD mode=back dt=.025 order=2 ; true
r10tst-20-pfm	mkdir -p out ; python ref.py point-face HARD dt=0.00625 f=.7 ; true
r10tst-20-threea	mkdir -p out ; python ref.py three HARD dt=0.0125 ; true
