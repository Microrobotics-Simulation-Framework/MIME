r9spl-2-m1	python mtri.py glide-tri H=.5 h0=.25 dt=.05 && python mtri.py glide-tri H=.5 h0=.25 dt=.025
r9spl-2-m2	python mtri.py glide-tri H=.5 h0=.25 dt=.0125
r9spl-2-m3	python mtri.py glide-tri H=.25 h0=.25 dt=.05 && python mtri.py glide-tri H=.25 h0=.25 dt=.025
r9spl-2-m4	python mtri.py spin-tri H=.5 h0=.25 dt=.05 && python mtri.py spin-tri H=.5 h0=.25 dt=.025
r9spl-2-m5	python mtri.py glide-box H=.5 h0=.25 dt=.05 && python mtri.py glide-box H=.5 h0=.25 dt=.025
r9spl-2-m6	python mtri.py spin-box H=.5 h0=.25 dt=.05 && python mtri.py spin-box H=.5 h0=.25 dt=.025
r9spl-2-k1	python mtri.py corner H=.5 lay=1.2 h0=.25 dt=.05 && python mtri.py corner H=.5 lay=1.2 h0=.25 dt=.025
r9spl-2-k2	python mtri.py corner H=.5 lay=1.2 h0=.25 hc=.002 dt=.05
r9spl-2-k3	python mtri.py corner H=.5 lay=1.2 h0=.25 ng=7 gs=8 gt=8 dt=.05
r9spl-2-k4	python mtri.py corner H=.25 lay=.8 lev=1 h0=.25 levd=1 hc=.004 dt=.05
r9spl-2-k5	python mtri.py corner H=.5 lay=1.2 h0=.25 slope=0 dt=.05
r9spl-2-g1	python mtri.py glide-tri H=.5 h0=.25 dt=.05 ng=7 gs=8 gq=10
