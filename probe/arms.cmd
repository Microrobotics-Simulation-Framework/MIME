r10tst-15-faces-m	mkdir -p out ; python ref.py faces HARD dt=0.00625 f=.7 ; true
r10tst-15-pointface-a	mkdir -p out ; python ref.py point-face HARD dt=0.00625 ; true
r10tst-15-pointface-b	mkdir -p out ; python ref.py point-face HARD dt=0.003125 ; true
