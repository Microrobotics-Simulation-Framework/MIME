r10tst-4-corner-m	mkdir -p out ; python ref.py corner FLAGSHIP dt=0.00625 f=.7 ; true
r10tst-4-faces-a	mkdir -p out ; python ref.py faces FLAGSHIP dt=0.00625 ; true
r10tst-4-faces-b	mkdir -p out ; python ref.py faces FLAGSHIP dt=0.003125 ; true
r10tst-4-faces-m	mkdir -p out ; python ref.py faces FLAGSHIP dt=0.00625 f=.7 ; true
r10tst-4-pointface-a	mkdir -p out ; python ref.py point-face FLAGSHIP dt=0.00625 ; true
