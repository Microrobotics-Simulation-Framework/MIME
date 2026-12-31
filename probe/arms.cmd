r10tst-1-boxtour-a	mkdir -p out ; python ref.py box-tour FLAGSHIP dt=0.0125 ; true
r10tst-1-boxtour-b	mkdir -p out ; python ref.py box-tour FLAGSHIP dt=0.00625 ; true
r10tst-1-boxtour-m	mkdir -p out ; python ref.py box-tour FLAGSHIP dt=0.0125 f=.7 ; true
r10tst-1-strand-a	mkdir -p out ; python ref.py strand FLAGSHIP dt=0.0125 ; true
r10tst-1-strand-b	mkdir -p out ; python ref.py strand FLAGSHIP dt=0.00625 ; true
r10tst-1-strand-m	mkdir -p out ; python ref.py strand FLAGSHIP dt=0.0125 f=.7 ; true
r10tst-1-three-a	mkdir -p out ; python ref.py three FLAGSHIP dt=0.0125 ; true
r10tst-1-three-b	mkdir -p out ; python ref.py three FLAGSHIP dt=0.00625 ; true
r10tst-1-three-m	mkdir -p out ; python ref.py three FLAGSHIP dt=0.0125 f=.7 ; true
r10tst-1-tilt-a	mkdir -p out ; python ref.py tilt FLAGSHIP dt=0.0125 g_laywall=.02 ; true
r10tst-1-tilt-b	mkdir -p out ; python ref.py tilt FLAGSHIP dt=0.00625 g_laywall=.02 ; true
r10tst-1-tilt-m	mkdir -p out ; python ref.py tilt FLAGSHIP dt=0.0125 f=.7 g_laywall=.02 ; true
