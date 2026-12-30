s0	python ale9.py spin-box FLAGSHIP dt=.0125 f=1; python ale9.py spin-disc FLAGSHIP dt=.0125 f=1; python ale9.py spin-disc FLAGSHIP dt=.0125 f=1 order=1
s1	for o in "dt=.025 f=1" "dt=.05 f=1 order=1" "dt=.025 f=1 order=1" "dt=.0125 f=1.5"; do python ale9.py spin-box FLAGSHIP $o; python ale9.py spin-disc FLAGSHIP $o; done
s2	python ale9.py spin-box FLAGSHIP dt=.0125 f=1 order=1
g0	for o in .05 .025 .0125; do python ale9.py glide-disc FLAGSHIP dt=$o f=1 order=1; done
g1	for o in .05 .025 .0125; do python ale9.py glide-box FLAGSHIP dt=$o f=1 order=1; done
g2	for o in .05 .025 .0125; do python ale9.py glide-box-floor FLAGSHIP dt=$o f=1 order=1; done
h0	python ale9.py glide-box HARD dt=.025 f=1 T=.1
