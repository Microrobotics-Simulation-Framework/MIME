ga	python det.py glide-box .25 .05 T=.6 adv=awake
gf	python det.py glide-box .25 .05 T=.6 adv=field
sa	python det.py spin-box .25 .05 T=.6 adv=awake
sf	python det.py spin-box .25 .05 T=.6 adv=field
v0	python det.py vtb .25 .05 T=.6
va	python det.py vtb .25 .05 T=.6 adv=awake
vf	python det.py vtb .25 .05 T=.6 adv=field
nf	python det.py ntb .25 .05 T=.6 adv=field
nx	python det.py ntb .25 .05 T=.6; python det.py ntb .3333333333333333 .05 T=.6; python det.py ntb .5 .05 T=.6
w1	python det.py glide-box .5 .05 T=.8 L=12x9; python det.py glide-box .5 .05 T=.8 L=12x9.5; python det.py spin-box .5 .05 T=.8 L=12x9; python det.py spin-box .5 .05 T=.8 L=12x9.5
w2	python det.py glide-disc .25 .05 T=.8 L=8x4.75; python det.py glide-disc .25 .05 T=.8 L=8x5; python det.py glide-disc .5 .05 T=.8 L=12x7
n1	python det.py glide-box .25 .05 T=.6 L=8x4.5
t0	python det.py glide-disc .25 .05 T=1 L=12x12 tip=0 gr=8 gt=8
tf	python det.py glide-disc .25 .05 T=1 L=12x12 tip=0 gr=8 gt=8 adv=field
