r10jmp-5-a5	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-5  ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-5  ; true
r10jmp-5-a6	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-6  ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-6  ; true
r10jmp-5-a7	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-7  ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-7  ; true
r10jmp-5-a5f	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-5 wid=.125 ; true
r10jmp-5-a6f	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 top=1 ridge=1e-10 agree=1e-6 wid=.125 ; true
