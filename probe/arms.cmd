a	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6
b	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6 tau=1e-14
c	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6 weak=1e-5
d	mkdir -p out ; python mtri.py spin-box H=.25 h0=.5 dt=.05 T=.6 tau=1e-14
e	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6 Lw=1.6
f	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6 Lw=1.6 tau=1e-14
g	mkdir -p out ; python mtri.py glide-box H=.25 h0=.5 dt=.05 T=.6 Lw=1.6 weak=1e-5
