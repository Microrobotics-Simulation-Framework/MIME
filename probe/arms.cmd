r10tst-14-meetoff-hm	mkdir -p out ; python ref.py meet-off HARD c=.1 dt=.0125 f=.7 gmin=3e-7 ; true
r10tst-14-corner-a	mkdir -p out ; python ref.py corner HARD dt=0.00625 ; true
r10tst-14-corner-b	mkdir -p out ; python ref.py corner HARD dt=0.003125 ; true
r10tst-14-corner-m	mkdir -p out ; python ref.py corner HARD dt=0.00625 f=.7 ; true
r10tst-14-faces-a	mkdir -p out ; python ref.py faces HARD dt=0.00625 ; true
r10tst-14-faces-b	mkdir -p out ; python ref.py faces HARD dt=0.003125 ; true
