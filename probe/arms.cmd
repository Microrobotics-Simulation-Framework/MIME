r10aps-r-a	mkdir -p out ; timeout 3300 python ref.py meet-off HARD c=.2 dt=.025 f=1.6 gmin=6e-7 T=.6 ; true
r10aps-r-b	mkdir -p out ; timeout 3300 python ref.py meet-off HARD c=.1 dt=.0125 f=1.6 gmin=6e-7 T=.6 ; true
