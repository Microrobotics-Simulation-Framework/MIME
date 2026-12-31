r10tst-17-stripb	mkdir -p out ; python ref.py strand HARD dt=0.00625 ; true
r10tst-17-stripm	mkdir -p out ; python ref.py strand HARD dt=0.0125 f=.7 ; true
r10tst-17-tilta	mkdir -p out ; python ref.py tilt HARD dt=0.0125 ; python ref.py tilt HARD dt=0.00625 ; true
