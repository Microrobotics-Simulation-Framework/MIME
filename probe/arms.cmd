r10jmp-7-acc5	mkdir -p out ; python acc.py S2 H=.5 T=1 dt=.05 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; python acc.py S2 H=.5 T=1 dt=.025 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; python acc.py S2 H=.5 T=1 dt=.0125 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; true
r10jmp-7-acc25	mkdir -p out ; python acc.py S2 H=.25 T=1 dt=.05 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; python acc.py S2 H=.25 T=1 dt=.025 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; python acc.py S2 H=.25 T=1 dt=.0125 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; true
r10jmp-7-acc125	mkdir -p out ; python acc.py S2 H=.125 T=1 dt=.05 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; python acc.py S2 H=.125 T=1 dt=.025 arms=1e-8:diag:old,1e-8:diag:read,1e-8:diag:two ; true
r10jmp-7-twf	mkdir -p out ; python whole.py S2 H=.125 T=.75 top=1 shifts=17 wid=.125 ridge=1e-8 carry=two ; true
r10jmp-7-d	mkdir -p out ; python whole.py S2 H=.5 T=.75 top=1 shifts=17 dt=.025 ; python whole.py S2 H=.25 T=.75 top=1 shifts=17 dt=.025 ; true
r10jmp-7-df	mkdir -p out ; python whole.py S2 H=.125 T=.75 top=1 shifts=13 wid=.125 dt=.025 ; true
r10jmp-7-dr	mkdir -p out ; python whole.py S2 H=.5 T=.75 top=1 shifts=17 dt=.025 ridge=1e-8 carry=read ; python whole.py S2 H=.25 T=.75 top=1 shifts=17 dt=.025 ridge=1e-8 carry=read ; true
r10jmp-7-c5	mkdir -p out ; python whole.py C2 H=.5 T=.75 top=1 shifts=17 ; true
r10jmp-7-c5r	mkdir -p out ; python whole.py C2 H=.5 T=.75 top=1 shifts=17 ridge=1e-8 carry=read ; true
r10jmp-7-c25	mkdir -p out ; python whole.py C2 H=.25 T=.75 top=1 shifts=9 ; true
r10jmp-7-c25r	mkdir -p out ; python whole.py C2 H=.25 T=.75 top=1 shifts=9 ridge=1e-8 carry=read ; true
