r10jmp-3-on	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1  ; python whole.py S2 H=.25 T=.75 shifts=17 top=1  ; true
r10jmp-3-d8	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-8 ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-8 ; true
r10jmp-3-m6	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-6 kind=mass ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-6 kind=mass ; true
r10jmp-3-b6	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-6 kind=bend ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-6 kind=bend ; true
r10jmp-3-tw	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-8 carry=two ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-8 carry=two ; true
r10jmp-3-b6t	mkdir -p out ; python whole.py S2 H=.5 T=.75 shifts=17 top=1 ridge=1e-6 kind=bend carry=two ; python whole.py S2 H=.25 T=.75 shifts=17 top=1 ridge=1e-6 kind=bend carry=two ; true
r10jmp-3-onf	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 top=1 wid=.125  ; true
r10jmp-3-d8f	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 top=1 wid=.125 ridge=1e-8 ; true
r10jmp-3-b6f	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=17 top=1 wid=.125 ridge=1e-6 kind=bend ; true
r10jmp-3-b6tf	mkdir -p out ; python whole.py S2 H=.125 T=.75 shifts=9 top=1 wid=.125 ridge=1e-6 kind=bend carry=two ; true
r10jmp-3-acc	mkdir -p out ; python acc.py S2 H=.5 T=1 arms=1e-8:diag:old,1e-6:mass:old,1e-6:bend:old,1e-5:bend:old,1e-8:diag:two,1e-6:bend:two,1e-8:diag:flat ; python acc.py S2 H=.25 T=1 arms=1e-8:diag:old,1e-6:mass:old,1e-6:bend:old,1e-5:bend:old,1e-8:diag:two,1e-6:bend:two,1e-8:diag:flat ; python acc.py S2 H=.125 T=1 arms=1e-8:diag:old,1e-6:mass:old,1e-6:bend:old,1e-5:bend:old,1e-8:diag:two,1e-6:bend:two,1e-8:diag:flat ; true
