wg	python det.py glide-box .25 .05 T=.6 weak=1e-5
ws	python det.py spin-box .25 .05 T=.6 weak=1e-5
wv	python det.py vtb .25 .05 T=.6 weak=1e-5
wn	python det.py ntb .25 .05 T=.6 weak=1e-5
wm	python det.py nsb .25 .05 T=.6 weak=1e-5; python det.py ngb .25 .05 T=.6 weak=1e-5
e7	python det.py glide-box .25 .05 T=.6 weak=1e-7; python det.py glide-box .25 .05 T=.6 weak=1e-6; python det.py glide-box .25 .05 T=.6 weak=1e-4
g8	python det.py glide-box .25 .05 T=.6 weak=1e-5 gp=8
f8	python det.py glide-box .25 .05 T=.6 film=0 gp=8
n8	python det.py ntb .3333333333333333 .05 T=.6 weak=1e-5 gp=8; python det.py ntb .3333333333333333 .05 T=.6 weak=1e-5
n0	python det.py ntb .3333333333333333 .05 T=.6 film=0; python det.py ntb .5 .05 T=.6 film=0; python det.py ntb .5 .05 T=.6 weak=2e-5
d0	python det.py glide-disc .25 .05 T=1 L=12x12 tip=0 weak=1e-5; python det.py glide-disc .25 .05 T=.8 L=8x5 weak=1e-5
h1	python det.py glide-box .25 .025 T=.6 weak=1e-5
h2	python det.py ntb .25 .025 T=.6 weak=1e-5
h3	python det.py spin-box .25 .025 T=.6 weak=1e-5
