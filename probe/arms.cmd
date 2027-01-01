r10ju3-u8a-xf1-h-b	mkdir -p out ; python ref.py F1 HARD dt=0.003125 ; true
r10ju3-u8a-xf1-h-a	mkdir -p out ; python ref.py F1 HARD dt=0.00625 ; true
r10ju3-u8a-xf1-h-m	mkdir -p out ; python ref.py F1 HARD dt=0.00625 f=.7 ; true
r10ju3-u8a-xt1-h-b	mkdir -p out ; python ref.py T1 HARD dt=0.003125 ; true
r10ju3-u8a-xt1-h-a	mkdir -p out ; python ref.py T1 HARD dt=0.00625 ; true
r10ju3-u8a-xt1-h-m	mkdir -p out ; python ref.py T1 HARD dt=0.00625 f=.7 ; true
