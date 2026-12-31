r10tst-18-tiltm	mkdir -p out ; python ref.py tilt HARD dt=0.0125 f=.7 ; true
r10tst-18-toura	mkdir -p out ; python ref.py box-tour HARD dt=0.0125 ; python ref.py box-tour HARD dt=0.00625 ; true
r10tst-18-tourm	mkdir -p out ; python ref.py box-tour HARD dt=0.0125 f=.7 ; true
