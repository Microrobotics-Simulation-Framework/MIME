c0	mkdir -p out && python weakmany.py old mtri.py corner H=.5 lay=1.2 h0=.25 dt=.05
c1	mkdir -p out && python weakmany.py 1e-5 mtri.py corner H=.5 lay=1.2 h0=.25 dt=.05
c2	mkdir -p out && WAY=1 python weakmany.py 1e-5 mtri.py corner H=.5 lay=1.2 h0=.25 dt=.05
g1	mkdir -p out && WAY=1 python weakmany.py 1e-5 mtri.py glide-box H=.5 h0=.25 dt=.05
g2	mkdir -p out && WAY=1 python weakmany.py 1e-5 mtri.py glide-tri H=.5 h0=.25 dt=.05
g3	mkdir -p out && WAY=1 python weakmany.py 1e-5 mtri.py spin-box H=.5 h0=.25 dt=.05
g4	mkdir -p out && WAY=1 python weakmany.py 1e-5 mtri.py spin-tri H=.5 h0=.25 dt=.05
