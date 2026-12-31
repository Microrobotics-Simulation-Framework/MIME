r10tst-3-meetoff-fa	mkdir -p out ; python ref.py meet-off FLAGSHIP c=.1 dt=.0125 gmin=3e-5 ; true
r10tst-3-meetoff-fb	mkdir -p out ; python ref.py meet-off FLAGSHIP c=.05 dt=.00625 gmin=3e-5 ; true
r10tst-3-meetoff-fm	mkdir -p out ; python ref.py meet-off FLAGSHIP c=.1 dt=.0125 f=.7 gmin=3e-5 ; true
r10tst-3-corner-a	mkdir -p out ; python ref.py corner FLAGSHIP dt=0.00625 ; true
r10tst-3-corner-b	mkdir -p out ; python ref.py corner FLAGSHIP dt=0.003125 ; true
