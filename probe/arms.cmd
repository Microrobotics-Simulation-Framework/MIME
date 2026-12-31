r10tst-25-pair-fa	mkdir -p out ; timeout 58m python ref.py pair FLAGSHIP dt=0.00625 ; true
r10tst-25-pair-fb	mkdir -p out ; timeout 58m python ref.py pair FLAGSHIP dt=0.003125 ; true
r10tst-25-pair-fm	mkdir -p out ; timeout 58m python ref.py pair FLAGSHIP dt=0.00625 f=.7 ; true
r10tst-25-pair-ha	mkdir -p out ; timeout 58m python ref.py pair HARD dt=0.00625 ; true
r10tst-25-pair-hb	mkdir -p out ; timeout 58m python ref.py pair HARD dt=0.003125 ; true
r10tst-25-pair-hm	mkdir -p out ; timeout 58m python ref.py pair HARD dt=0.00625 f=.7 ; true
