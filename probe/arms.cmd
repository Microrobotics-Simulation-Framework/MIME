g0	python det.py glide-box .25 .05 T=.6
g1	python det.py glide-box .25 .05 T=.6 film=0
g2	python det.py glide-box .25 .05 T=.6 adv=zero
g3	python det.py glide-box .25 .05 T=.6 nq=6
g4	python det.py glide-box .25 .05 T=.6 adv=old
s0	python det.py spin-box .25 .05 T=.6
s1	python det.py spin-box .25 .05 T=.6 film=0
s2	python det.py spin-box .25 .05 T=.6 adv=zero
s3	python det.py spin-box .25 .05 T=.6 nq=6
b2	python det.py glide-box .25 .05 T=.6 L=12x12 film=0 B=2
b5	python det.py glide-box .25 .05 T=.6 L=12x12 film=0 B=5
d5	python det.py glide-disc .25 .05 T=.6 L=12x12 film=0 B=5
e1	python eig.py glide-box .25 .05 3; python eig.py glide-box .25 .05 3 film=0; python eig.py spin-box .25 .05 3
e2	python eig.py glide-box .25 .05 3 L=12x12 film=0 B=2; python eig.py glide-box .25 .05 3 L=12x12 film=0 B=5
